import cv2
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))

known_names = []
known_embeddings = []

def recognize(emb, threshold=0.5):
    if not known_embeddings:
        return "Unknown"
    sims = [float(np.dot(emb, e)) for e in known_embeddings]  # cosine similarity
    best = int(np.argmax(sims))
    return known_names[best] if sims[best] > threshold else "Unknown"

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Controls: 's' = save/name the biggest face, 'q' = quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    faces = app.get(frame)
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        name = recognize(f.normed_embedding)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, name, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Face Recognition - s=save, q=quit", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s") and faces:
        biggest = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        name = input("Enter name for this face: ").strip()
        if name:
            known_names.append(name)
            known_embeddings.append(biggest.normed_embedding)
            print(f"Saved '{name}'!")

cap.release()
cv2.destroyAllWindows()