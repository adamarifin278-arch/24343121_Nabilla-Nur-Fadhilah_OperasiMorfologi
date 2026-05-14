import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# =========================
# LOAD IMAGE
# =========================

img_text = cv2.imread("OCR.png", 0)
img_obj = cv2.imread("Overlapping.png", 0)

# =========================
# THRESHOLDING
# =========================

_, thresh_text = cv2.threshold(
    img_text,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

_, thresh_obj = cv2.threshold(
    img_obj,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# =========================
# STRUCTURING ELEMENT
# =========================

square3 = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (3,3)
)

cross5 = cv2.getStructuringElement(
    cv2.MORPH_CROSS,
    (5,5)
)

ellipse7 = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (7,7)
)

# =========================
# EROSI
# =========================

start = time.time()

erosi1 = cv2.erode(
    thresh_text,
    square3,
    iterations=1
)

erosi2 = cv2.erode(
    thresh_text,
    square3,
    iterations=2
)

end = time.time()

waktu_erosi = end - start

# =========================
# DILASI
# =========================

start = time.time()

dilasi1 = cv2.dilate(
    thresh_text,
    square3,
    iterations=1
)

dilasi2 = cv2.dilate(
    thresh_text,
    square3,
    iterations=2
)

end = time.time()

waktu_dilasi = end - start

# =========================
# OPENING
# =========================

opening = cv2.morphologyEx(
    thresh_text,
    cv2.MORPH_OPEN,
    cross5
)

# =========================
# CLOSING
# =========================

closing = cv2.morphologyEx(
    thresh_text,
    cv2.MORPH_CLOSE,
    cross5
)

# =========================
# MORPHOLOGICAL GRADIENT
# =========================

gradient = cv2.morphologyEx(
    thresh_text,
    cv2.MORPH_GRADIENT,
    square3
)

# =========================
# TOP HAT
# =========================

tophat = cv2.morphologyEx(
    img_text,
    cv2.MORPH_TOPHAT,
    square3
)

# =========================
# BLACK HAT
# =========================

blackhat = cv2.morphologyEx(
    img_text,
    cv2.MORPH_BLACKHAT,
    square3
)

# =========================
# OCR PREPROCESSING
# =========================

blur = cv2.GaussianBlur(
    img_text,
    (3,3),
    0
)

thresh_ocr = cv2.threshold(
    blur,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)[1]

ocr_open = cv2.morphologyEx(
    thresh_ocr,
    cv2.MORPH_OPEN,
    square3
)

ocr_result = cv2.morphologyEx(
    ocr_open,
    cv2.MORPH_CLOSE,
    square3
)

# =========================
# COUNTING OBJECT
# =========================

opening_obj = cv2.morphologyEx(
    thresh_obj,
    cv2.MORPH_OPEN,
    square3,
    iterations=2
)

sure_bg = cv2.dilate(
    opening_obj,
    square3,
    iterations=3
)

dist = cv2.distanceTransform(
    opening_obj,
    cv2.DIST_L2,
    5
)

_, sure_fg = cv2.threshold(
    dist,
    0.5 * dist.max(),
    255,
    0
)

sure_fg = np.uint8(sure_fg)

unknown = cv2.subtract(
    sure_bg,
    sure_fg
)

num_labels, markers = cv2.connectedComponents(
    sure_fg
)

markers = markers + 1

markers[unknown == 255] = 0

img_color = cv2.cvtColor(
    img_obj,
    cv2.COLOR_GRAY2BGR
)

markers = cv2.watershed(
    img_color,
    markers
)

img_color[markers == -1] = [0,0,255]

jumlah_objek = len(np.unique(markers)) - 2

# =========================
# WAKTU KOMPUTASI
# =========================

print("Waktu Erosi :", waktu_erosi)
print("Waktu Dilasi :", waktu_dilasi)

# =========================
# HASIL COUNTING
# =========================

print("Jumlah objek =", jumlah_objek)

# =========================
# VISUALISASI
# =========================

titles = [
    "Original",
    "Threshold",
    "Erosi",
    "Dilasi",
    "Opening",
    "Closing",
    "Gradient",
    "Top Hat",
    "Black Hat"
]

images = [
    img_text,
    thresh_text,
    erosi1,
    dilasi1,
    opening,
    closing,
    gradient,
    tophat,
    blackhat
]

plt.figure(figsize=(15,10))

for i in range(len(images)):

    plt.subplot(3,3,i+1)

    plt.imshow(images[i], cmap='gray')

    plt.title(titles[i])

    plt.axis("off")

plt.tight_layout()

plt.show()

# =========================
# OCR RESULT
# =========================

plt.figure(figsize=(12,4))

plt.subplot(1,4,1)
plt.imshow(img_text, cmap='gray')
plt.title("Original")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(thresh_ocr, cmap='gray')
plt.title("Threshold")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(ocr_open, cmap='gray')
plt.title("Opening")
plt.axis("off")

plt.subplot(1,4,4)
plt.imshow(ocr_result, cmap='gray')
plt.title("OCR Final")
plt.axis("off")

plt.tight_layout()

plt.show()

# =========================
# COUNTING RESULT
# =========================

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(thresh_obj, cmap='gray')
plt.title("Threshold")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(dist, cmap='jet')
plt.title("Distance")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
plt.title("Watershed")
plt.axis("off")

plt.tight_layout()

plt.show()