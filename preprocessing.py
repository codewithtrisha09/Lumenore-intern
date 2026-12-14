import cv2


def preprocess(image):
    if image is None:
        raise ValueError("Invalid image")

    color = cv2.resize(
        image, (128, 128),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(smooth, 50, 150)

    return color, smooth, edges


