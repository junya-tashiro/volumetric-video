#!/usr/bin/env python3
"""
複数フレームのPLYを特定視点からレンダリングして動画を生成
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import open3d as o3d
import cv2
from tqdm import tqdm
import subprocess

def render_pcd_to_image(pcd: o3d.geometry.PointCloud, 
                        camera_pos: np.ndarray,
                        look_at: np.ndarray,
                        up: np.ndarray,
                        image_size: tuple = (800, 800),
                        point_size: float = 2.0,
                        background_pcd: o3d.geometry.PointCloud = None,
                        fixed_camera_params: o3d.camera.PinholeCameraParameters = None,
                        override_pose: bool = False) -> np.ndarray:
    """
    点群を特定視点からレンダリング
    
    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        点群
    camera_pos : np.ndarray
        カメラ位置 (3,)
    look_at : np.ndarray
        視点中心 (3,)
    up : np.ndarray
        上方向 (3,)
    image_size : tuple
        画像サイズ (height, width)
    point_size : float
        点のサイズ
    background_pcd : o3d.geometry.PointCloud
        背景点群（オプション）
    
    Returns
    -------
    image : np.ndarray
        レンダリング画像 (H, W, 3)
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=image_size[1], height=image_size[0], visible=False)
    
    # 1. まず「前景（メインの点群）」だけを追加
    # ここで reset_bounding_box=True (デフォルト) になり、前景基準のスケールが決まる
    vis.add_geometry(pcd)
    
    # 2. カメラ姿勢を設定
    ctr = vis.get_view_control()
    if fixed_camera_params is not None:
        ctr.convert_from_pinhole_camera_parameters(
            fixed_camera_params,
            allow_arbitrary=True
        )
        if override_pose:
            ctr.set_lookat(look_at)
            ctr.set_front(camera_pos - look_at)
            ctr.set_up(up)
    else:
        ctr.set_lookat(look_at)
        ctr.set_front(camera_pos - look_at)
        ctr.set_up(up)
        # ズームを1.0（基準）に固定
        ctr.set_zoom(1.0) 
    
    # 3. 背景があれば「後から」追加
    # reset_bounding_box=False にすることで、前景で決まった視界を絶対に動かさない
    if background_pcd is not None:
        vis.add_geometry(background_pcd, reset_bounding_box=False)
    
    # レンダリング
    vis.poll_events()
    vis.update_renderer()
    
    # 画像を取得
    image = vis.capture_screen_float_buffer(do_render=True)
    image = np.asarray(image)
    
    # RGB画像に変換
    image = (image * 255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    vis.destroy_window()
    
    return image

def compute_fixed_camera_params(pcd: o3d.geometry.PointCloud,
                                camera_pos: np.ndarray,
                                look_at: np.ndarray,
                                up: np.ndarray,
                                image_size: tuple = (800, 800)) -> o3d.camera.PinholeCameraParameters:
    """
    最初のフレームを基準に固定カメラパラメータを作成
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=image_size[1], height=image_size[0], visible=False)
    vis.add_geometry(pcd)

    ctr = vis.get_view_control()
    ctr.set_lookat(look_at)
    ctr.set_front(camera_pos - look_at)
    ctr.set_up(up)
    ctr.set_zoom(1.0)

    vis.poll_events()
    vis.update_renderer()
    params = ctr.convert_to_pinhole_camera_parameters()
    vis.destroy_window()
    return params



def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="PLYファイルを動画化")
    parser.add_argument('--input-dir', type=str, default='output',
                       help='入力PLYディレクトリ')
    parser.add_argument('--output-video', type=str, default='output_video.mp4',
                       help='出力動画ファイル')
    parser.add_argument('--fps', type=int, default=30,
                       help='動画フレームレート')
    parser.add_argument('--camera-pos', type=float, nargs=3, 
                       default=[3.0, 3.0, 3.0],
                       help='カメラ位置 (x y z)')
    parser.add_argument('--look-at', type=float, nargs=3,
                       default=[0.0, 0.0, 0.0],
                       help='視点中心 (x y z)')
    parser.add_argument('--up', type=float, nargs=3,
                       default=[0.0, 0.0, 1.0],
                       help='上方向 (x y z)')
    parser.add_argument('--image-size', type=int, nargs=2,
                       default=[800, 800],
                       help='画像サイズ (height width)')
    parser.add_argument('--point-size', type=float, default=2.0,
                       help='点のサイズ')
    parser.add_argument('--orbit', action='store_true',
                       help='カメラを円周上で移動させながらレンダリング')
    parser.add_argument('--orbit-deg', type=float, default=60.0,
                       help='移動範囲（度）。orbit-start/end未指定時に使用')
    parser.add_argument('--orbit-dir', type=str, default='cw',
                       choices=['cw', 'ccw'],
                       help='回転方向（cw:時計回り, ccw:反時計回り）')
    parser.add_argument('--orbit-start-deg', type=float, default=None,
                       help='開始角度（度）。初期角からの相対値')
    parser.add_argument('--orbit-end-deg', type=float, default=None,
                       help='終了角度（度）。初期角からの相対値')
    parser.add_argument('--freeze-orbit', action='store_true',
                       help='あるフレームで時間停止し、原点周りに一周オービット')
    parser.add_argument('--freeze-frame', type=int, default=None,
                       help='時間停止を開始するフレーム番号（0-based）')
    parser.add_argument('--freeze-orbit-frames', type=int, default=120,
                       help='停止中のオービットフレーム数')
    parser.add_argument('--freeze-orbit-deg', type=float, default=360.0,
                       help='停止中の回転角（度）')
    parser.add_argument('--background-ply', type=str, default=None,
                       help='背景PLYファイルパス (e.g., data/plane_only/plane_only.ply)')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_video = Path(args.output_video)
    
    print("=" * 60)
    print("PLY → 動画レンダリング")
    print("=" * 60)
    
    # PLYファイルを探す
    ply_files = sorted(input_dir.glob("frame_*.ply"))
    
    if not ply_files:
        print(f"エラー: {input_dir} にPLYファイルが見つかりません")
        return
    
    print(f"\n入力: {len(ply_files)} フレーム")
    print(f"  最初: {ply_files[0].name}")
    print(f"  最後: {ply_files[-1].name}")
    
    print(f"\nカメラ設定:")
    print(f"  位置: {args.camera_pos}")
    print(f"  視点: {args.look_at}")
    print(f"  上向: {args.up}")
    if args.orbit:
        print("  モード: オービット")
        print(f"  方向: {args.orbit_dir}")
        if args.orbit_start_deg is not None or args.orbit_end_deg is not None:
            print(f"  範囲: {args.orbit_start_deg}° → {args.orbit_end_deg}°")
        else:
            print(f"  範囲: {args.orbit_deg}°")
    if args.freeze_orbit:
        print("  モード: フリーズオービット")
        print(f"  停止フレーム: {args.freeze_frame}")
        print(f"  オービットフレーム数: {args.freeze_orbit_frames}")
        print(f"  回転角: {args.freeze_orbit_deg}°")
    
    # 一時フォルダ作成
    temp_dir = Path("temp_frames")
    temp_dir.mkdir(exist_ok=True)
    
    camera_pos = np.array(args.camera_pos, dtype=np.float32)
    look_at = np.array(args.look_at, dtype=np.float32)
    up = np.array(args.up, dtype=np.float32)

    # オービット設定
    if args.orbit:
        base_xy = camera_pos[:2] - look_at[:2]
        radius = float(np.linalg.norm(base_xy))
        if radius < 1e-6:
            print("エラー: orbit には look_at と異なる camera_pos が必要です")
            return
        base_angle = float(np.arctan2(base_xy[1], base_xy[0]))

        if args.orbit_start_deg is not None or args.orbit_end_deg is not None:
            if args.orbit_start_deg is None or args.orbit_end_deg is None:
                print("エラー: orbit-start-deg と orbit-end-deg は両方指定してください")
                return
            start_offset = np.deg2rad(args.orbit_start_deg)
            end_offset = np.deg2rad(args.orbit_end_deg)
        else:
            direction = -1.0 if args.orbit_dir == 'cw' else 1.0
            start_offset = 0.0
            end_offset = direction * np.deg2rad(args.orbit_deg)

        orbit_angles = np.linspace(base_angle + start_offset,
                                   base_angle + end_offset,
                                   len(ply_files))

    if args.freeze_orbit and args.orbit:
        print("エラー: orbit と freeze-orbit は同時に使えません")
        return

    if args.freeze_orbit and args.freeze_frame is None:
        print("エラー: freeze-orbit を使う場合は freeze-frame を指定してください")
        return
    
    print(f"\nレンダリング中...")
    
    # 背景PLYを読み込み（指定されている場合）
    background_pcd = None
    if args.background_ply:
        bg_ply_path = Path(args.background_ply)
        if bg_ply_path.exists():
            background_pcd = o3d.io.read_point_cloud(str(bg_ply_path))
            print(f"背景PLY読み込み: {bg_ply_path} ({len(background_pcd.points)} 点)")
        else:
            print(f"警告: 背景PLY が見つかりません: {bg_ply_path}")
    
    # 固定視点時は最初フレームのbbox基準でカメラパラメータを固定
    fixed_camera_params = None
    if not args.orbit:
        first_pcd = o3d.io.read_point_cloud(str(ply_files[0]))
        fixed_camera_params = compute_fixed_camera_params(
            first_pcd,
            camera_pos=camera_pos,
            look_at=look_at,
            up=up,
            image_size=tuple(args.image_size)
        )

    print(f"\nレンダリング中...")
    
    # 各フレームをレンダリング
    output_frame_idx = 0
    for frame_idx, ply_path in enumerate(tqdm(ply_files, desc="フレーム")):
        # PLY読み込み
        pcd = o3d.io.read_point_cloud(str(ply_path))

        # フレームごとのカメラ位置（オービット）
        if args.orbit:
            angle = orbit_angles[frame_idx]
            cam_x = look_at[0] + radius * np.cos(angle)
            cam_y = look_at[1] + radius * np.sin(angle)
            cam_z = camera_pos[2]
            cam_pos_frame = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        else:
            cam_pos_frame = camera_pos
        
        # レンダリング（背景があれば渡す）
        image = render_pcd_to_image(
            pcd, 
            camera_pos=cam_pos_frame,
            look_at=look_at,
            up=up,
            image_size=tuple(args.image_size),
            point_size=args.point_size,
            background_pcd=background_pcd,
            fixed_camera_params=fixed_camera_params
        )
        
        # フレーム画像を保存
        frame_path = temp_dir / f"frame_{output_frame_idx:04d}.png"
        cv2.imwrite(str(frame_path), image)
        output_frame_idx += 1

        # フリーズオービット（時間停止して同一フレームを回転）
        if args.freeze_orbit and frame_idx == args.freeze_frame:
            base_xy = camera_pos[:2]
            radius_xy = float(np.linalg.norm(base_xy))
            if radius_xy < 1e-6:
                print("エラー: freeze-orbit には原点と異なる camera_pos が必要です")
                return
            base_angle = float(np.arctan2(base_xy[1], base_xy[0]))
            orbit_angles = np.linspace(
                base_angle,
                base_angle + np.deg2rad(args.freeze_orbit_deg),
                args.freeze_orbit_frames,
                endpoint=False
            )

            for angle in orbit_angles:
                cam_x = radius_xy * np.cos(angle)
                cam_y = radius_xy * np.sin(angle)
                cam_z = camera_pos[2]
                cam_pos_orbit = np.array([cam_x, cam_y, cam_z], dtype=np.float32)

                image = render_pcd_to_image(
                    pcd,
                    camera_pos=cam_pos_orbit,
                    look_at=look_at,
                    up=up,
                    image_size=tuple(args.image_size),
                    point_size=args.point_size,
                    background_pcd=background_pcd,
                    fixed_camera_params=fixed_camera_params,
                    override_pose=True
                )

                frame_path = temp_dir / f"frame_{output_frame_idx:04d}.png"
                cv2.imwrite(str(frame_path), image)
                output_frame_idx += 1
    
    print(f"\nフレーム保存完了: {temp_dir}")
    
    # ffmpegで動画化
    print(f"\n動画化中...")
    
    frame_pattern = str(temp_dir / "frame_%04d.png")
    cmd = [
        'ffmpeg',
        '-y',  # 上書き許可
        '-framerate', str(args.fps),
        '-i', frame_pattern,
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        str(output_video)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"\n✅ 動画生成完了: {output_video}")
    else:
        print(f"\n❌ ffmpegエラー: {result.stderr}")
    
    print(f"\n一時フレームは {temp_dir} に残っています")
    print(f"削除するには: rm -rf {temp_dir}")

if __name__ == "__main__":
    main()
