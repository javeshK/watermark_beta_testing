import cv2
from watermark.embed import embed_watermark
from watermark.extract import extract_watermark, user_id_to_bits, bits_to_user_id

img = cv2.imread('dataset/User_001/0001.jpg')
if img is None:
    raise SystemExit('image not found')

for uid in range(10):
    bits = user_id_to_bits(uid)
    wm = embed_watermark(img, bits)
    ext = extract_watermark(wm)
    decoded = bits_to_user_id(ext)
    print(uid, bits.tolist(), ext.tolist(), decoded)
