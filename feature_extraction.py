import cv2
import numpy as np
from skimage.feature import hog
from preprocessing import preprocess


def extract(image):

    color, gray, edges = preprocess(image)

    # Contour detection
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    rectangles = 0
    round_shapes = 0

    # Shape detection
    for c in contours:

        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)

        if area < 12 or perimeter == 0:
            continue

        approx = cv2.approxPolyDP(
            c, 0.03 * perimeter, True
        )

        if len(approx) == 4:
            rectangles += 1

        circularity = (4 * np.pi * area) / (perimeter ** 2)

        if circularity > 0.75:
            round_shapes += 1

    # Line detection
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        20,
        minLineLength=15,
        maxLineGap=4
    )

    horizontal = 0
    vertical = 0
    diagonal = 0

    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1,4):

            dx = abs(int(x2) - int(x1))
            dy = abs(int(y2) - int(y1))

            if dy < 0.2 * dx:
                horizontal += 1

            elif dx < 0.2 * dy:
                vertical += 1

            else:
                diagonal += 1

    # Circle detection
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        1.2,
        12,
        param1=100,
        param2=25,
        minRadius=3,
        maxRadius=64
    )

    circle_count = 0

    if circles is not None:
        circle_count = len(circles[0])

    # Shape features
    shapes = [
        len(contours),
        rectangles,
        round_shapes,
        horizontal,
        vertical,
        diagonal,
        circle_count,
        np.mean(edges > 0)
    ]

    # Color histogram features
    hist = []

    for i in range(3):

        channel_hist = cv2.calcHist(
            [color], [i], None, [16], [0, 256]
        )

        channel_hist = channel_hist.ravel() / gray.size

        hist.append(channel_hist)

    # HOG features
    h = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    # Combine all features
    return np.concatenate([shapes, *hist, h])