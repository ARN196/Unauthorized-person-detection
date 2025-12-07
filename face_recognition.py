import os
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from tqdm import tqdm
import argparse

# Path for known faces
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "known_faces")


def preprocess_face(img):
    """Improves face lighting and normalizes."""
    face_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    face_yuv[:, :, 0] = cv2.equalizeHist(face_yuv[:, :, 0])
    face_bgr = cv2.cvtColor(face_yuv, cv2.COLOR_YUV2BGR)
    face_resized = cv2.resize(face_bgr, (160, 160))
    return face_resized


def clean_label(folder_name, file_name):
    """Keep original capitalization and spacing in filenames."""
    base = os.path.splitext(file_name)[0].replace("_", " ").strip()
    folder = folder_name.capitalize()
    return f"{base} ({folder})"



def load_known_embeddings():
    """
    Loads all known faces from data/known_faces and computes embeddings.
    Returns lists of known names, embeddings, and initialized models.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mtcnn = MTCNN(keep_all=True, device=device, min_face_size=20, thresholds=[0.5, 0.6, 0.6])
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    known_names = []
    known_embs = []

    print("\n📂 Loading known face embeddings...")
    for folder_name in os.listdir(DATA_DIR):
        folder_path = os.path.join(DATA_DIR, folder_name)
        if not os.path.isdir(folder_path):
            continue

        for file in os.listdir(folder_path):
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            boxes, _ = mtcnn.detect(img_rgb)

            if boxes is not None:
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box)                    
                    face_bgr = img[y1:y2, x1:x2]
                    if face_bgr.size == 0:
                        continue

                    face = preprocess_face(face_bgr)
                    face_t = torch.tensor(face.transpose((2, 0, 1))).unsqueeze(0).float() / 255.0
                    with torch.no_grad():
                        emb = resnet(face_t.to(device)).cpu().numpy()[0]
                        emb = emb / np.linalg.norm(emb)

                    # ✅ Clean, readable label (e.g. “Pm China (Parent)”)
                    label = clean_label(folder_name, file)
                    known_names.append(label)
                    known_embs.append(emb)

    known_embs = np.array(known_embs)
    print(f"✅ Loaded {len(known_names)} known faces:")
    print(known_names)
    return known_names, known_embs, mtcnn, resnet


def detect_faces_in_frame(frame, known_names, known_embs, mtcnn, resnet, sim_threshold: float = 0.55):
    """
    Detects faces in the given frame and matches them to known embeddings.
    Returns dictionary of bounding boxes → names.
    """
    face_results = {}
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb_frame)

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face = preprocess_face(face)
            face_t = torch.tensor(face.transpose((2, 0, 1))).unsqueeze(0).float() / 255.0

            # Ensure inference runs on the same device as the model
            device = next(resnet.parameters()).device if hasattr(resnet, 'parameters') else torch.device('cpu')
            with torch.no_grad():
                emb = resnet(face_t.to(device)).cpu().numpy()[0]
                emb = emb / np.linalg.norm(emb)

            label = "Unknown"
            if len(known_embs) > 0:
                sims = known_embs @ emb
                best_idx = int(np.argmax(sims))
                best_sim = float(np.max(sims))

                if best_sim >= sim_threshold:
                    label = known_names[best_idx]

            face_results[(x1, y1, x2, y2)] = label

    return face_results, list(face_results.values())


def run_face_video_processing(input_filename: str, output_name: str = "output_faces.mp4", progress_callback=None) -> str:
    """Process a video file with face recognition only and save annotated output.

    input_filename: name of file placed under data/input_videos
    output_name: output video file name under data/output_videos
    progress_callback: optional callable(progress [0..1], message)
    """
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    INPUT_DIR = os.path.join(BASE_DIR, "data", "input_videos")
    OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output_videos")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    input_path = os.path.join(INPUT_DIR, input_filename)
    output_path = os.path.join(OUTPUT_DIR, output_name)

    # Load models
    known_names, known_embs, mtcnn, resnet = load_known_embeddings()

    cap = cv2.VideoCapture(input_path)
    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        print("❌ Could not read video.")
        return None

    h, w = first_frame.shape[:2]
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    pbar = None
    if progress_callback is None and total_frames > 0:
        pbar = tqdm(total=total_frames, desc="Processing Faces", unit="frame")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # Update progress
        frame_idx += 1
        if progress_callback and total_frames > 0:
            progress_callback(frame_idx / total_frames, f"Processing frame {frame_idx}/{total_frames}")
        elif pbar is not None:
            pbar.update(1)

        # Face recognition and annotate
        face_results, _ = detect_faces_in_frame(frame, known_names, known_embs, mtcnn, resnet)
        for (x1, y1, x2, y2), label in face_results.items():
            color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        out.write(frame)

    cap.release()
    out.release()
    if pbar is not None:
        pbar.close()

    print(f"\n✅ Face-only output saved at: {output_path}")
    return output_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args()

    known_names, known_embs, mtcnn, resnet = load_known_embeddings()

    backend = getattr(cv2, 'CAP_DSHOW', None)
    if backend is None:
        backend = getattr(cv2, 'CAP_MSMF', getattr(cv2, 'CAP_ANY', 0))
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera, getattr(cv2, 'CAP_ANY', 0))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        if args.width > 0: cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        if args.height > 0: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass

    win_name = "Webcam - Face"
    try:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except Exception:
        pass

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        faces, _ = detect_faces_in_frame(frame, known_names, known_embs, mtcnn, resnet)
        for (x1, y1, x2, y2), label in faces.items():
            color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow(win_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
