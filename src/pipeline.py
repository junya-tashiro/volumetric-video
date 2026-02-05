"""
フレーム処理パイプライン
"""

import numpy as np
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import functools

from src.camera_model import CameraModel
from src.voxel_carving import VoxelGrid, VoxelCarver, HierarchicalVoxelCarver
from src.color_voting import ColorVoter
from src.rendering import PointCloudRenderer
from src.utils import (
    load_camera_params, load_scene_bbox, load_image, load_mask, 
    get_frame_files
)

# GPU加速モジュール（オプション）
try:
    from src.gpu_acceleration import GPUVoxelCarver, GPUColorVoter
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False


class VolumetricVideoPipeline:
    """ボリュメトリックビデオ処理パイプライン"""
    
    def __init__(self, data_dir: Path, output_dir: Path, resolution: int = 256, 
                 use_hierarchical: bool = True, use_incremental: bool = False,
                 use_gpu: bool = False, gpu_device: Optional[str] = None):
        """
        Parameters
        ----------
        data_dir : Path
            入力データディレクトリ (data/)
        output_dir : Path
            出力ディレクトリ (output/)
        resolution : int
            最終ボクセル解像度（デフォルト: 256）
        use_hierarchical : bool
            階層的Carving（Octree）を使用するか（デフォルト: True）
        use_incremental : bool
            インクリメンタルCarvingを使用するか（デフォルト: False）
        use_gpu : bool
            GPU加速を使用するか（デフォルト: False）
        gpu_device : Optional[str]
            GPUデバイス指定（'cuda', 'mps', 'cpu'）
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_hierarchical = use_hierarchical
        self.use_incremental = use_incremental
        self.use_gpu = use_gpu
        self.previous_occupied = None  # インクリメンタルCarving用
        
        # GPU使用時のチェック
        if use_gpu and not GPU_AVAILABLE:
            print("Warning: GPU acceleration not available. Install PyTorch: pip install torch")
            self.use_gpu = False
        
        # パラメータ読み込み
        camera_params = load_camera_params(self.data_dir / "camera_params.json")
        bbox_min, bbox_max = load_scene_bbox(self.data_dir / "scene_bbox.json")
        
        # カメラ初期化
        self.cameras = []
        for cam_name in sorted(camera_params.keys()):
            cam_data = camera_params[cam_name]
            cam = CameraModel(
                K=cam_data["K"],
                R=cam_data["R"],
                t=cam_data["t"],
                image_width=cam_data["image_width"],
                image_height=cam_data["image_height"]
            )
            self.cameras.append(cam)
        
        # ボクセルグリッド初期化
        self.voxel_grid = VoxelGrid(bbox_min, bbox_max, resolution=resolution)
        
        # Carver 初期化（GPU or CPU）
        if self.use_gpu:
            self.carver = GPUVoxelCarver(self.cameras, self.voxel_grid, device=gpu_device)
            self.color_voter = GPUColorVoter(self.cameras, device=gpu_device, min_valid_cameras=2)
        elif use_hierarchical:
            self.carver = HierarchicalVoxelCarver(
                self.cameras, self.voxel_grid, 
                hierarchical_levels=[64, 128, 256]
            )
            self.color_voter = ColorVoter(self.cameras, min_valid_cameras=2)
        else:
            self.carver = VoxelCarver(self.cameras, self.voxel_grid)
            self.color_voter = ColorVoter(self.cameras, min_valid_cameras=2)
        
        # レンダラー初期化
        voxel_size = float(np.min(self.voxel_grid.voxel_size))
        self.renderer = PointCloudRenderer(voxel_size, point_size_factor=1.0)
    
    def process_frame(self, frame_num: int, save_images: bool = True) -> bool:
        """
        1フレームを処理
        
        Parameters
        ----------
        frame_num : int
            フレーム番号
        save_images : bool
            レンダリング画像を保存するか
        
        Returns
        -------
        success : bool
            処理成功フラグ
        """
        # フレームファイル取得
        frame_files = get_frame_files(self.data_dir, frame_num)
        
        if not frame_files or len(frame_files) == 0:
            print(f"Frame {frame_num:04d}: No files found")
            return False
        
        # RGB・マスク画像読み込み
        num_cameras = len(self.cameras)
        rgb_images = []
        masks = []
        
        for cam_idx in range(num_cameras):
            if cam_idx not in frame_files:
                print(f"Frame {frame_num:04d}: Camera {cam_idx} missing")
                return False
            
            rgb_path, mask_path = frame_files[cam_idx]
            rgb = load_image(rgb_path)
            mask = load_mask(mask_path)
            
            # BGRをRGBに変換
            rgb = rgb[:, :, :3][:, :, ::-1]
            
            rgb_images.append(rgb)
            masks.append(mask)
        
        # Voxel Carving（インクリメンタル対応）
        if self.use_incremental and self.previous_occupied is not None:
            occupied_centers = self.carver.carve_frame_incremental(
                masks, self.previous_occupied
            )
        else:
            occupied_centers = self.carver.carve_frame(masks)
        
        if len(occupied_centers) == 0:
            print(f"Frame {frame_num:04d}: No voxels survived carving")
            return False
        
        # 次フレーム用に保存
        if self.use_incremental:
            self.previous_occupied = occupied_centers.copy()
        
        # Color Voting
        colors, valid_indices = self.color_voter.vote_colors(
            occupied_centers, rgb_images, masks
        )
        
        if len(valid_indices) == 0:
            print(f"Frame {frame_num:04d}: No voxels survived color voting")
            return False
        
        # 有効なボクセルのみを使用
        valid_centers = occupied_centers[valid_indices]
        
        # PLY出力
        pcd = self.renderer.create_point_cloud(valid_centers, colors)
        ply_path = self.output_dir / f"frame_{frame_num:04d}.ply"
        self.renderer.save_point_cloud_ply(pcd, ply_path)
        
        # レンダリング画像を保存
        if save_images:
            img_path = self.output_dir / f"render_{frame_num:04d}.png"
            self.renderer.render_and_capture(pcd, img_path)
        
        return True
    
    def process_all_frames(self, save_images: bool = True) -> None:
        """
        全フレームを処理
        
        Parameters
        ----------
        save_images : bool
            レンダリング画像を保存するか
        """
        # フレーム数を取得
        frame_files_0 = get_frame_files(self.data_dir, 0)
        if not frame_files_0:
            print("No frames found in data directory")
            return
        
        num_frames = 0
        frame_num = 0
        while True:
            files = get_frame_files(self.data_dir, frame_num)
            if not files:
                break
            num_frames += 1
            frame_num += 1
        
        print(f"Processing {num_frames} frames...")
        
        for frame_num in tqdm(range(num_frames)):
            self.process_frame(frame_num, save_images=save_images)
    
    def process_all_frames_parallel(self, save_images: bool = True, 
                                    num_workers: Optional[int] = None) -> None:
        """
        全フレームを並列処理
        
        Parameters
        ----------
        save_images : bool
            レンダリング画像を保存するか
        num_workers : Optional[int]
            並列ワーカー数（Noneの場合は自動設定）
        """
        # GPU使用時は並列処理をサポートしない（GPUテンソルのプロセス間共有問題）
        if self.use_gpu:
            print("Warning: GPU mode does not support parallel processing.")
            print("Falling back to sequential processing...")
            self.process_all_frames(save_images=save_images)
            return
        # フレーム数を取得
        frame_files_0 = get_frame_files(self.data_dir, 0)
        if not frame_files_0:
            print("No frames found in data directory")
            return
        
        num_frames = 0
        frame_num = 0
        while True:
            files = get_frame_files(self.data_dir, frame_num)
            if not files:
                break
            num_frames += 1
            frame_num += 1
        
        if num_workers is None:
            num_workers = max(1, cpu_count() - 1)  # 1コアは余裕として残す
        
        print(f"Processing {num_frames} frames with {num_workers} workers...")
        
        # 並列処理のための関数（インスタンスメソッドは直接使えないので）
        process_func = functools.partial(
            _process_frame_worker,
            data_dir=self.data_dir,
            output_dir=self.output_dir,
            cameras=self.cameras,
            voxel_grid=self.voxel_grid,
            carver=self.carver,
            color_voter=self.color_voter,
            renderer=self.renderer,
            save_images=save_images
        )
        
        # マルチプロセス実行
        with Pool(num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_func, range(num_frames)),
                total=num_frames
            ))
        
        success_count = sum(results)
        print(f"Successfully processed {success_count}/{num_frames} frames")


def _process_frame_worker(frame_num: int, data_dir: Path, output_dir: Path,
                          cameras: List[CameraModel], voxel_grid: VoxelGrid,
                          carver, color_voter: ColorVoter, 
                          renderer: PointCloudRenderer,
                          save_images: bool) -> bool:
    """
    並列処理用のワーカー関数
    
    Parameters
    ----------
    frame_num : int
        フレーム番号
    (その他のパラメータは VolumetricVideoPipeline のメンバー変数)
    
    Returns
    -------
    success : bool
        処理成功フラグ
    """
    # フレームファイル取得
    frame_files = get_frame_files(data_dir, frame_num)
    
    if not frame_files or len(frame_files) == 0:
        return False
    
    # RGB・マスク画像読み込み
    num_cameras = len(cameras)
    rgb_images = []
    masks = []
    
    for cam_idx in range(num_cameras):
        if cam_idx not in frame_files:
            return False
        
        rgb_path, mask_path = frame_files[cam_idx]
        rgb = load_image(rgb_path)
        mask = load_mask(mask_path)
        
        # BGRをRGBに変換
        rgb = rgb[:, :, :3][:, :, ::-1]
        
        rgb_images.append(rgb)
        masks.append(mask)
    
    # Voxel Carving
    occupied_centers = carver.carve_frame(masks)
    
    if len(occupied_centers) == 0:
        return False
    
    # Color Voting
    colors, valid_indices = color_voter.vote_colors(
        occupied_centers, rgb_images, masks
    )
    
    if len(valid_indices) == 0:
        return False
    
    # 有効なボクセルのみを使用
    valid_centers = occupied_centers[valid_indices]
    
    # PLY出力
    pcd = renderer.create_point_cloud(valid_centers, colors)
    ply_path = output_dir / f"frame_{frame_num:04d}.ply"
    renderer.save_point_cloud_ply(pcd, ply_path)
    
    # レンダリング画像を保存
    if save_images:
        img_path = output_dir / f"render_{frame_num:04d}.png"
        renderer.render_and_capture(pcd, img_path)
    
    return True
