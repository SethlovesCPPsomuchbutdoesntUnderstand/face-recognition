from insightface.app import FaceAnalysis
from insightface.data import get_image

app = FaceAnalysis(providers=["CPUExecutionProvider"])  # force CPU
app.prepare(ctx_id=-1)                                   # -1 = CPU

faces = app.get(get_image("t1"))                         # bundled sample image
print(f"Found {len(faces)} faces")
print(f"First face embedding shape: {faces[0].embedding.shape}")