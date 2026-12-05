"""
main.py
Inference + ADE evaluation entrypoint for OpenEMMA on a Qwen2.5-VL-3B-
Instruct backbone (build_model.py): loads a trained checkpoint, runs it
over nuScenes scenes, reconstructs predicted trajectories with a
kinematic bicycle-model integration, and reports per-scene ADE@1s/2s/3s.

Scenes run in chunks of --chunk-size (default 10); each finished chunk is
saved as one zip in --output-dir. Re-running the same command resumes at the
first chunk without a zip, then writes the overall summary.json.
"""
import argparse
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import hashlib
import json
import shutil
import time
import zipfile
import zlib
from math import atan2

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from nuscenes import NuScenes
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from openemma.YOLO3D.inference import yolo3d_nuScenes
from utils import EstimateCurvatureFromTrajectory, IntegrateCurvatureForPoints, OverlayTrajectory, WriteImageSequenceToVideo
from build_model import build_openemma
from prompts import build_prompt

OBS_LEN = 10
FUT_LEN = 10
TTL_LEN = OBS_LEN + FUT_LEN
DT = 0.5

# EDIT ME (or set the OPENEMMA_QWEN_PATH env var): local directory holding
# Qwen2.5-VL-3B-Instruct's weights/config/processor files -- must be a real
# path on disk, not a HF Hub repo id. If your Kaggle input's
# preprocessor_config.json isn't recognized by the installed transformers
# version, fix it in a working copy (e.g. symlink the input dir into
# /kaggle/working/ and patch image_processor_type/processor_class there)
# and point this at that copy -- not the raw input. Keep in sync with
# train_openemma.py's PRETRAINED.
BASE_PRETRAINED = os.environ.get("OPENEMMA_QWEN_PATH", "/kaggle/working/qwen2.5-vl-3b-fixed")

# Fixed (MIN==MAX) visual-token budget -- every frame becomes exactly the
# same sequence length, matching train_openemma.py so inference sees what
# the model was actually trained on, and keeping memory use predictable.
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 256 * 28 * 28


def load_model_and_processor(base_pretrained=BASE_PRETRAINED, trained_checkpoint_path=None):
    model = build_openemma(base_pretrained, trained_checkpoint_path=trained_checkpoint_path).cuda().eval()
    processor = AutoProcessor.from_pretrained(base_pretrained, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return model, processor


def predict_step(image_path, obs_velocities, obs_curvatures, model, processor):
    obs_norm = np.linalg.norm(obs_velocities, axis=1)
    obs_curv = obs_curvatures * 100
    obs = np.stack([obs_norm, obs_curv], axis=1)
    state = torch.from_numpy(obs.flatten().astype(np.float32)).unsqueeze(0).cuda()

    raw_lang = build_prompt(obs)

    img = Image.open(image_path).convert("RGB")
    message = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": raw_lang},
    ]}]
    text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(message)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)

    with torch.inference_mode():
        pred = model(**inputs, states=state, eval=True)

    return pred[0].cpu().numpy().tolist(), raw_lang


def run_inference_on_scenes(nusc, scenes, model, processor, output_dir, args, stats=None):
    results = []
    frame_count, frame_time_total = 0, 0.0

    for scene in scenes:
        name = scene["name"]
        token = scene["token"]

        # Diffusion sampling starts from random noise: seed it per scene (from
        # the scene's name, not its position in the run) so a scene gives the
        # same prediction whether it runs in one go or after a resume.
        torch.manual_seed((getattr(args, "seed", 0) + zlib.crc32(name.encode())) % (2 ** 31))
        first_sample_token, last_sample_token = scene["first_sample_token"], scene["last_sample_token"]

        front_camera_images, ego_poses, camera_params = [], [], []
        tok = first_sample_token
        while True:
            sample = nusc.get("sample", tok)
            cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            front_camera_images.append(os.path.join(nusc.dataroot, cam["filename"]))
            ego_poses.append(nusc.get("ego_pose", cam["ego_pose_token"]))
            camera_params.append(nusc.get("calibrated_sensor", cam["calibrated_sensor_token"]))
            if tok == last_sample_token:
                break
            tok = sample["next"]

        scene_length = len(front_camera_images)
        print(f"Scene {name} has {scene_length} frames")
        if scene_length < TTL_LEN:
            print(f"Scene {name} has less than {TTL_LEN} frames, skipping...")
            continue

        ego_world = np.array([p["translation"][:3] for p in ego_poses])
        ego_velocities = np.zeros_like(ego_world)
        ego_velocities[1:] = (ego_world[1:] - ego_world[:-1]) / DT
        ego_velocities[0] = ego_velocities[1]
        ego_curvatures = EstimateCurvatureFromTrajectory(ego_world)
        ego_speed = np.linalg.norm(ego_velocities, axis=1)

        if args.plot:
            estimated_points = IntegrateCurvatureForPoints(
                ego_curvatures[1:], ego_speed[1:], ego_world[0],
                atan2(ego_velocities[0][1], ego_velocities[0][0]), DT,
            )
            plt.plot(ego_world[:, 0], ego_world[:, 1], "r-", label="GT")
            plt.quiver(ego_world[:, 0], ego_world[:, 1], ego_velocities[:, 0], ego_velocities[:, 1], color="b")
            plt.plot(estimated_points[:, 0], estimated_points[:, 1], "g-", label="Reconstruction")
            plt.legend()
            plt.savefig(f"{output_dir}/{name}_interpolation.jpg")
            plt.close()

        cam_images_sequence = []
        ade1s_list, ade2s_list, ade3s_list = [], [], []

        for i in range(scene_length - TTL_LEN):
            frame_start = time.time()

            fut_world = ego_world[i + OBS_LEN:i + TTL_LEN, :2]
            obs_velocities = ego_velocities[i:i + OBS_LEN]
            obs_curvatures = ego_curvatures[i:i + OBS_LEN]
            current_position = ego_world[i + OBS_LEN - 1]
            current_pose = ego_poses[i + OBS_LEN - 1]
            current_camera_params = camera_params[i + OBS_LEN - 1]
            current_image = front_camera_images[i + OBS_LEN - 1]

            # YOLO3D boxes + trajectory overlay are visualization only --
            # skip them with --plot false (e.g. a full 150-scene test run).
            if args.plot:
                img = cv2.imread(current_image)
                img = yolo3d_nuScenes(img, calib=current_camera_params)[0]

            speed_curvature_pred, raw_lang = predict_step(current_image, obs_velocities, obs_curvatures, model, processor)
            speed_curvature_pred = speed_curvature_pred[:FUT_LEN]
            print(f"Got {len(speed_curvature_pred)} future actions: {speed_curvature_pred}")

            pred_len = min(FUT_LEN, len(speed_curvature_pred))
            pred_speeds = np.array(speed_curvature_pred)[:, 0]
            pred_curvatures = np.array(speed_curvature_pred)[:, 1] / 100
            pred_traj = np.zeros((pred_len, 3))
            pred_traj[:, :2] = IntegrateCurvatureForPoints(
                pred_curvatures, pred_speeds, current_position,
                atan2(obs_velocities[-1][1], obs_velocities[-1][0]), DT,
            )
            if args.plot:
                OverlayTrajectory(img, pred_traj.tolist(), current_camera_params, current_pose, color=(255, 0, 0), args=args)

            err = np.linalg.norm(fut_world[:pred_len] - pred_traj[:pred_len, :2], axis=1)
            ade = float(np.mean(err))
            ade1s_list.append(float(np.mean(err[:min(pred_len, 2)])))
            ade2s_list.append(float(np.mean(err[:min(pred_len, 4)])))
            ade3s_list.append(float(np.mean(err[:min(pred_len, 6)])))

            if args.plot:
                cam_images_sequence.append(img.copy())
                cv2.imwrite(f"{output_dir}/{name}_{i}_front_cam.jpg", img)

                plt.plot(fut_world[:, 0], fut_world[:, 1], "r-", label="GT")
                plt.plot(pred_traj[:, 0], pred_traj[:, 1], "b-", label="Pred")
                plt.legend()
                plt.title(f"Scene: {name}, Frame: {i}, ADE: {ade}")
                plt.savefig(f"{output_dir}/{name}_{i}_traj.jpg")
                plt.close()

                with open(f"{output_dir}/{name}_{i}_logs.txt", "w") as f:
                    f.write(f"Prompt: {raw_lang}\n")
                    f.write(f"Predicted speed/curvature (x100): {speed_curvature_pred}\n")
                    f.write(f"Average Displacement Error: {ade}\n")

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            frame_count += 1
            frame_time_total += time.time() - frame_start
            print(f"[frame {frame_count}] scene={name} idx={i} "
                  f"running_avg_frame_time={frame_time_total / frame_count:.3f}s")

        if not ade1s_list:
            print(f"Scene {name} produced no evaluable frames, skipping...")
            continue

        mean_ade1s, mean_ade2s, mean_ade3s = float(np.mean(ade1s_list)), float(np.mean(ade2s_list)), float(np.mean(ade3s_list))
        failure_rate = 100.0 * sum(1 for f in ade1s_list if f > 10) / len(ade1s_list)

        result = {
            "name": name, "token": token,
            "ade1s": mean_ade1s, "ade2s": mean_ade2s, "ade3s": mean_ade3s,
            "avgade": float(np.mean([mean_ade1s, mean_ade2s, mean_ade3s])),
            "failure_rate": failure_rate,
            "n_frames": len(ade1s_list),
        }
        results.append(result)

        with open(f"{output_dir}/ade_results.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")

        if args.plot:
            WriteImageSequenceToVideo(cam_images_sequence, f"{output_dir}/{name}")

    print(f"Inference done on {len(results)} scene(s). Frames processed: {frame_count}, "
          f"average frame time: {frame_time_total / max(frame_count, 1):.3f}s")
    if stats is not None:
        stats["frame_count"] = frame_count
        stats["frame_time_total"] = frame_time_total
    return results


# ---- Chunked, resumable evaluation -------------------------------------------
# Scenes are processed in chunks (default 10 scenes). Each finished chunk is
# packed into one zip -- its plots/videos/logs plus chunk_meta.json and its
# ade_results.jsonl rows -- and its loose files are removed. On every start,
# chunks whose zip already exists (in --output-dir or any --resume-dirs) are
# skipped and their results read back from the zip, so an interrupted run
# picks up at the first unfinished chunk and the final summary covers all
# scenes exactly as a single uninterrupted run would.
CHUNK_META = "chunk_meta.json"
CHUNK_RESULTS = "ade_results.jsonl"
_STORED_EXTS = (".jpg", ".jpeg", ".png", ".mp4")   # already compressed


def checkpoint_fingerprint(path):
    """Cheap identity for a checkpoint directory: names + sizes of its files and
    a hash of the small ones and of the first MB of the large ones."""
    h = hashlib.sha256()
    for fname in sorted(os.listdir(path)):
        fpath = os.path.join(path, fname)
        if not os.path.isfile(fpath):
            continue
        size = os.path.getsize(fpath)
        h.update(f"{fname}:{size};".encode())
        with open(fpath, "rb") as f:
            h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def chunk_zip_name(idx, first, last):
    return f"chunk_{idx:03d}_scenes_{first:03d}-{last:03d}.zip"


def read_chunk_zip(path):
    """(meta, results) from a finished chunk zip, or None if it is unreadable."""
    try:
        with zipfile.ZipFile(path) as zf:
            meta = json.loads(zf.read(CHUNK_META))
            lines = zf.read(CHUNK_RESULTS).decode().splitlines() if CHUNK_RESULTS in zf.namelist() else []
        return meta, [json.loads(line) for line in lines if line.strip()]
    except (zipfile.BadZipFile, KeyError, OSError, ValueError):
        return None


def write_chunk_zip(src_dir, zip_path):
    tmp_path = zip_path + ".tmp"
    with zipfile.ZipFile(tmp_path, "w") as zf:
        for fname in sorted(os.listdir(src_dir)):
            compress = zipfile.ZIP_STORED if fname.lower().endswith(_STORED_EXTS) else zipfile.ZIP_DEFLATED
            zf.write(os.path.join(src_dir, fname), arcname=fname, compress_type=compress)
    with zipfile.ZipFile(tmp_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt entry {bad} in freshly written {tmp_path}")
    os.replace(tmp_path, zip_path)


def run_chunked_evaluation(nusc, args, output_dir):
    scenes = list(nusc.scene)
    size = max(1, args.chunk_size)
    chunks = [scenes[i:i + size] for i in range(0, len(scenes), size)]
    fingerprint = checkpoint_fingerprint(args.epoch)
    search_dirs = [output_dir] + [d for d in (args.resume_dirs or []) if os.path.isdir(d)]

    done = {}   # chunk index -> (meta, results)
    for idx, chunk in enumerate(chunks):
        zname = chunk_zip_name(idx, idx * size, idx * size + len(chunk) - 1)
        for d in search_dirs:
            zpath = os.path.join(d, zname)
            if not os.path.exists(zpath):
                continue
            loaded = read_chunk_zip(zpath)
            if loaded is None:
                print(f"[resume] {zpath} is unreadable -- that chunk will be redone.")
                continue
            meta, results = loaded
            if meta.get("scenes") != [s["name"] for s in chunk] or meta.get("version") != args.version:
                raise SystemExit(f"{zpath} belongs to a different scene list/version -- use another --output-dir.")
            if meta.get("checkpoint_fingerprint") != fingerprint:
                raise SystemExit(f"{zpath} was made with a different checkpoint ({meta.get('checkpoint')}) -- "
                                 "use another --output-dir for this checkpoint.")
            if d != output_dir:
                shutil.copy2(zpath, os.path.join(output_dir, zname))
            done[idx] = (meta, results)
            break

    pending = [i for i in range(len(chunks)) if i not in done]
    print(f"{len(scenes)} scenes in {len(chunks)} chunks of up to {size}: "
          f"{len(done)} already done, {len(pending)} to run.")

    if pending:
        model, processor = load_model_and_processor(BASE_PRETRAINED, args.epoch)
        for idx in pending:
            chunk = chunks[idx]
            first, last = idx * size, idx * size + len(chunk) - 1
            print(f"==> Chunk {idx + 1}/{len(chunks)}: scenes {first}-{last}")
            work_dir = os.path.join(output_dir, f"_work_chunk_{idx:03d}")
            shutil.rmtree(work_dir, ignore_errors=True)   # leftovers of an interrupted attempt
            os.makedirs(work_dir)
            stats = {}
            results = run_inference_on_scenes(nusc, chunk, model, processor, work_dir, args, stats=stats)
            meta = {
                "chunk_index": idx, "scenes": [s["name"] for s in chunk],
                "version": args.version, "checkpoint": args.epoch,
                "checkpoint_fingerprint": fingerprint, "seed": args.seed, "plot": args.plot,
                "n_results": len(results), **stats,
            }
            with open(os.path.join(work_dir, CHUNK_META), "w") as f:
                json.dump(meta, f, indent=4)
            zpath = os.path.join(output_dir, chunk_zip_name(idx, first, last))
            write_chunk_zip(work_dir, zpath)
            shutil.rmtree(work_dir)
            done[idx] = (meta, results)
            print(f"==> Chunk {idx + 1}/{len(chunks)} saved: {zpath}")

    all_results, frame_count, frame_time_total = [], 0, 0.0
    for idx in range(len(chunks)):
        meta, results = done[idx]
        all_results.extend(results)
        frame_count += meta.get("frame_count", 0)
        frame_time_total += meta.get("frame_time_total", 0.0)
    with open(os.path.join(output_dir, CHUNK_RESULTS), "w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")
    return all_results, frame_count, frame_time_total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="qwen")
    # type=bool would treat any non-empty string (even "False") as True, so
    # parse the value explicitly. `--plot false` skips YOLO3D overlays,
    # per-frame plots and videos.
    parser.add_argument("--plot", type=lambda s: s.strip().lower() in ("1", "true", "yes", "y"), default=True)
    parser.add_argument("--epoch", type=str, default="/kaggle/working/OpenEMMApro/openemma_epoch0/")
    parser.add_argument("--dataroot", type=str, default="datasets/NuScenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--method", type=str, default="openemma")
    # Fixed (not timestamped) so a restarted run finds its finished chunks.
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Where chunk zips and the summary go "
                             "(default: <model-path>_results/<method>/<version>). Use a different "
                             "one per checkpoint.")
    parser.add_argument("--chunk-size", type=int, default=10, help="Scenes per zip package.")
    parser.add_argument("--resume-dirs", type=str, nargs="*", default=[],
                        help="Extra (e.g. read-only Kaggle input) folders to look in for finished "
                             "chunk zips; found ones are copied into --output-dir.")
    parser.add_argument("--seed", type=int, default=0, help="Base seed for diffusion sampling.")
    args = parser.parse_args()

    output_dir = args.output_dir or f"{args.model_path}_results/{args.method}/{args.version}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    nusc = NuScenes(version=args.version, dataroot=args.dataroot)
    print(f"Number of scenes: {len(nusc.scene)}")

    results, frame_count, frame_time_total = run_chunked_evaluation(nusc, args, output_dir)

    # Overall result for the whole split: mean of the per-scene metrics
    # (same convention as the per-scene ade_results.jsonl rows).
    if results:
        summary = {
            "checkpoint": args.epoch, "dataroot": args.dataroot, "version": args.version,
            "n_scenes": len(results),
            "n_frames": int(sum(r["n_frames"] for r in results)),
            "avg_frame_time_s": frame_time_total / max(frame_count, 1),
        }
        for key in ("ade1s", "ade2s", "ade3s", "avgade", "failure_rate"):
            summary[key] = float(np.mean([r[key] for r in results]))
        with open(f"{output_dir}/summary.json", "w") as f:
            json.dump(summary, f, indent=4)
        print(f"Overall ({summary['n_scenes']} scenes, {summary['n_frames']} frames): "
              f"ADE@1s={summary['ade1s']:.3f} ADE@2s={summary['ade2s']:.3f} "
              f"ADE@3s={summary['ade3s']:.3f} avgADE={summary['avgade']:.3f} m, "
              f"failure_rate={summary['failure_rate']:.2f}% -> {output_dir}/summary.json")
    else:
        print("No scene produced any evaluable frames -- nothing to summarize.")
