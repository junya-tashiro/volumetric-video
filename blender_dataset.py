#!/usr/bin/env python3
# ============================================================
# Phase 1 Volumetric Video Export Script
# Blender 3.6 / 4.x compatible
# ============================================================

import bpy
import os
import json
import math
import numpy as np
from mathutils import Vector

# ============================================================
# USER CONFIG
# ============================================================

OUTPUT_ROOT = bpy.path.abspath("//data")
FRAME_START = 0                 # 開始フレーム
FRAME_END = 29                  # 終了フレーム（含む）
NUM_CAMERAS = 8
BBOX_MARGIN_RATIO = 0.08
CAM_RADIUS_SCALE = 4.0
CAM_HEIGHT_OFFSET = 3.0

# ============================================================
# UTIL
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def mat4_to_np(m):
    return np.array([[m[i][j] for j in range(4)] for i in range(4)],
                    dtype=np.float64)

# ============================================================
# RENDER SETTINGS
# ============================================================

def setup_render_settings():
    scene = bpy.context.scene

    # ---- Render Engine (3.x / 4.x) ----
    engine_items = bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items.keys()
    if 'BLENDER_EEVEE_NEXT' in engine_items:
        scene.render.engine = 'BLENDER_EEVEE_NEXT'
    elif 'BLENDER_EEVEE' in engine_items:
        scene.render.engine = 'BLENDER_EEVEE'
    else:
        raise RuntimeError(f"Unsupported render engine: {engine_items}")

    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_depth = '8'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.use_motion_blur = False
    scene.render.film_transparent = True
    scene.render.dither_intensity = 0.0

    # ---- Color management ----
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # ---- Object Index Pass ----
    scene.view_layers["ViewLayer"].use_pass_object_index = True

# ============================================================
# FOREGROUND OBJECT SETUP
# ============================================================

def setup_pass_index():
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            # Plane は前景ではなく背景とする
            if obj.name == "Plane":
                obj.pass_index = 0  # 背景
            else:
                obj.pass_index = 1  # 前景

# ============================================================
# CAMERA SETUP
# ============================================================

def delete_all_cameras():
    for obj in list(bpy.data.objects):
        if obj.type == 'CAMERA':
            bpy.data.objects.remove(obj, do_unlink=True)

def compute_bbox_center_radius():
    pts = []
    for obj in bpy.data.objects:
        if obj.type != 'MESH':
            continue
        if obj.name == "Plane":
            continue
        for v in obj.bound_box:
            pts.append(obj.matrix_world @ Vector(v))

    pts = np.array(pts, dtype=np.float64)
    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)

    center = (bbox_min + bbox_max) * 0.5
    radius = np.linalg.norm(bbox_max - bbox_min) * 0.5
    return Vector(center.tolist()), radius

def create_cameras_auto():
    center, radius = compute_bbox_center_radius()
    cam_radius = radius * CAM_RADIUS_SCALE

    for i in range(NUM_CAMERAS):
        theta = 2 * math.pi * i / NUM_CAMERAS

        x = center.x + cam_radius * math.cos(theta)
        y = center.y + cam_radius * math.sin(theta)
        z = center.z + CAM_HEIGHT_OFFSET

        cam_data = bpy.data.cameras.new(f"cam_{i:02d}")
        cam_obj = bpy.data.objects.new(f"cam_{i:02d}", cam_data)
        bpy.context.collection.objects.link(cam_obj)

        cam_obj.location = (x, y, z)
        direction = center - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

def collect_cameras():
    cams = [o for o in bpy.data.objects if o.type == 'CAMERA']
    cams.sort(key=lambda x: x.name)
    if len(cams) != NUM_CAMERAS:
        raise RuntimeError(f"Expected {NUM_CAMERAS} cameras, found {len(cams)}")
    return cams

# ============================================================
# CAMERA PARAMETERS
# ============================================================

def compute_camera_params(cameras):
    scene = bpy.context.scene
    W = scene.render.resolution_x
    H = scene.render.resolution_y

    cam_params = {}

    # Blenderカメラローカル座標系 → OpenCV座標系の変換
    # Blenderカメラ: X=右, Y=上, -Z=前(視線)
    # OpenCV: X=右, Y=下, Z=前
    # 変換: X' = X, Y' = -Y, Z' = -Z
    A = np.array([
        [ 1,  0,  0],
        [ 0, -1,  0],
        [ 0,  0, -1],
    ], dtype=np.float64)

    for cam in cameras:
        cam_data = cam.data

        fx = cam_data.lens * W / cam_data.sensor_width
        fy = fx
        cx = W / 2.0
        cy = H / 2.0

        K = [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ]

        M_wc = mat4_to_np(cam.matrix_world)
        
        # デバッグ: カメラ位置を出力
        cam_pos_world = M_wc[:3, 3]
        print(f"DEBUG: {cam.name} position (world): {cam_pos_world}")
        
        M_cw = np.linalg.inv(M_wc)
        
        # デバッグ: 逆行列の並進成分を出力
        print(f"DEBUG: {cam.name} M_cw[:3, 3]: {M_cw[:3, 3]}")

        R = (A @ M_cw[:3, :3]).tolist()
        t = (A @ M_cw[:3, 3]).tolist()
        
        # デバッグ: 最終的な t を出力
        print(f"DEBUG: {cam.name} t (final): {t}")

        cam_params[cam.name] = {
            "image_width": W,
            "image_height": H,
            "K": K,
            "R": R,
            "t": t,
        }

    return cam_params

# ============================================================
# SCENE BBOX
# ============================================================

def compute_scene_bbox():
    """全フレームを考慮したシーン全体のバウンディングボックスを計算"""
    scene = bpy.context.scene
    all_pts = []
    
    # 各フレームでオブジェクトの bbox を計算
    for frame_id in range(FRAME_START, FRAME_END + 1):
        scene.frame_set(frame_id)
        bpy.context.view_layer.update()
        
        pts = []
        for obj in bpy.data.objects:
            if obj.type != 'MESH':
                continue
            if obj.name == "Plane":
                continue
            for v in obj.bound_box:
                pts.append(obj.matrix_world @ Vector(v))
        
        all_pts.extend(pts)
        print(f"Frame {frame_id}: {len(pts)} vertices collected")

    all_pts = np.array(all_pts, dtype=np.float64)
    bbox_min = all_pts.min(axis=0)
    bbox_max = all_pts.max(axis=0)

    center = 0.5 * (bbox_min + bbox_max)
    extent = (bbox_max - bbox_min) * (0.5 + BBOX_MARGIN_RATIO)

    return {
        "bbox_min": (center - extent).tolist(),
        "bbox_max": (center + extent).tolist(),
    }

# ============================================================
# COMPOSITOR (MASK)
# ============================================================

def setup_compositor(mask_name):
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    rl = tree.nodes.new("CompositorNodeRLayers")
    idmask = tree.nodes.new("CompositorNodeIDMask")
    combine = tree.nodes.new("CompositorNodeCombineColor")
    out = tree.nodes.new("CompositorNodeOutputFile")

    idmask.index = 1

    out.base_path = bpy.path.abspath("//")
    out.file_slots[0].path = mask_name
    out.format.file_format = 'PNG'
    out.format.color_mode = 'BW'
    out.format.color_depth = '8'

    index_output = None
    for sock in rl.outputs:
        if sock.name in ("IndexOB", "Index Object"):
            index_output = sock
            break
    if index_output is None:
        raise RuntimeError("Object Index output not found")

    tree.links.new(index_output, idmask.inputs["Index"])
    for ch in ("Red", "Green", "Blue"):
        tree.links.new(idmask.outputs["Alpha"], combine.inputs[ch])
    tree.links.new(combine.outputs["Image"], out.inputs[0])

# ============================================================
# RENDER LOOP
# ============================================================

def render_all(cameras):
    scene = bpy.context.scene

    for idx, frame_id in enumerate(range(FRAME_START, FRAME_END + 1)):
        scene.frame_set(frame_id)

        for cam_idx, cam in enumerate(cameras):
            cam_dir = os.path.join(OUTPUT_ROOT, f"cam_{cam_idx:02d}")
            ensure_dir(cam_dir)

            scene.camera = cam

            # ---- RGB ----
            scene.render.filepath = os.path.join(
                cam_dir, f"rgb_{idx:04d}.png"
            )
            bpy.ops.render.render(write_still=True)

# ============================================================
# RENDER PLANE ONLY
# ============================================================

def render_plane_only(cameras):
    """Plane のみを全カメラでレンダリング（オブジェクトなし画像）"""
    scene = bpy.context.scene
    
    # 全オブジェクト（Plane 除く）を非表示に
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.name != "Plane":
            obj.hide_render = True
    
    # フレーム0でセット
    scene.frame_set(0)
    
    # 全カメラでレンダリング
    for cam_idx, cam in enumerate(cameras):
        scene.camera = cam
        
        cam_dir = os.path.join(OUTPUT_ROOT, "plane_only")
        ensure_dir(cam_dir)
        
        scene.render.filepath = os.path.join(cam_dir, f"plane_only_{cam_idx:02d}.png")
        bpy.ops.render.render(write_still=True)
    
    # 非表示を戻す
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.name != "Plane":
            obj.hide_render = False
    
    print("Plane only images saved to: plane_only/ (8 cameras)")

# ============================================================
# EXPORT PLANE ONLY (PLY)
# ============================================================

def export_plane_only_ply():
    """Plane のみを PLY 点群として保存"""
    plane_obj = bpy.data.objects.get("Plane")
    if plane_obj is None:
        raise RuntimeError("Plane object not found")

    # 既存選択を退避
    prev_selected = [obj for obj in bpy.context.selected_objects]
    prev_active = bpy.context.view_layer.objects.active

    try:
        # Plane のみ選択
        bpy.ops.object.select_all(action='DESELECT')
        plane_obj.select_set(True)
        bpy.context.view_layer.objects.active = plane_obj

        out_dir = os.path.join(OUTPUT_ROOT, "plane_only")
        ensure_dir(out_dir)
        out_path = os.path.join(out_dir, "plane_only.ply")

        # Blender 4.x 以降は wm.ply_export に変更されている
        if hasattr(bpy.ops, "wm") and hasattr(bpy.ops.wm, "ply_export"):
            kwargs = {"filepath": out_path}
            try:
                prop_names = bpy.ops.wm.ply_export.get_rna_type().properties.keys()
            except Exception:
                prop_names = []

            # 選択オブジェクトのみをエクスポートするプロパティを検出
            if "export_selected_objects" in prop_names:
                kwargs["export_selected_objects"] = True
            elif "use_selection" in prop_names:
                kwargs["use_selection"] = True
            elif "selection" in prop_names:
                # enum 系の場合は SELECTED を使う
                kwargs["selection"] = "SELECTED"

            try:
                bpy.ops.wm.ply_export(**kwargs)
            except TypeError:
                # プロパティ指定で失敗した場合は最小引数で再試行
                bpy.ops.wm.ply_export(filepath=out_path)
        elif hasattr(bpy.ops, "export_mesh") and hasattr(bpy.ops.export_mesh, "ply"):
            bpy.ops.export_mesh.ply(
                filepath=out_path,
                use_selection=True,
                use_mesh_modifiers=True,
            )
        else:
            raise RuntimeError("PLY export operator not found in this Blender version")

        print("Plane only point cloud saved to: plane_only/plane_only.ply")
    finally:
        # 選択状態を復元
        bpy.ops.object.select_all(action='DESELECT')
        for obj in prev_selected:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = prev_active

# ============================================================
# MAIN
# ============================================================

def main():
    ensure_dir(OUTPUT_ROOT)

    setup_render_settings()
    setup_pass_index()

    delete_all_cameras()
    create_cameras_auto()

    cameras = collect_cameras()
    
    # シーンを更新してmatrix_worldを反映
    bpy.context.view_layer.update()

    with open(os.path.join(OUTPUT_ROOT, "camera_params.json"), "w") as f:
        json.dump(compute_camera_params(cameras), f, indent=2)

    with open(os.path.join(OUTPUT_ROOT, "scene_bbox.json"), "w") as f:
        json.dump(compute_scene_bbox(), f, indent=2)

    render_all(cameras)
    
    # Plane のみレンダリング
    render_plane_only(cameras)

    # Plane のみ点群保存（PLY）
    export_plane_only_ply()

    print("=== Phase 1 Volumetric Export Completed ===")

if __name__ == "__main__":
    main()
