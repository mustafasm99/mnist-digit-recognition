
import cv2
import numpy as np

from app.inference import predict_image


# Average stroke width of an MNIST digit once it is scaled into its 20x20 box.
MNIST_STROKE_WIDTH = 2.3


def estimate_stroke_width(binary):
    """
    Estimate the average stroke width of a binary shape.

    A stroke of length L and width w has area ~ L*w and perimeter ~ 2L,
    so w ~ 2 * area / perimeter.
    """

    contours, _ = cv2.findContours(
        binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    area = float(np.count_nonzero(binary))

    if perimeter == 0:
        return 0.0

    return 2.0 * area / perimeter


def normalize_stroke(digit_image, scale):
    """
    Thicken thin strokes / thin thick strokes so that after scaling by
    `scale` the stroke width matches MNIST. Pen thickness then no longer
    changes the prediction.
    """

    width = estimate_stroke_width(digit_image)

    if width == 0:
        return digit_image

    target = MNIST_STROKE_WIDTH / scale        # target width before scaling
    radius = int(round((target - width) / 2))

    if radius == 0:
        return digit_image

    size = 2 * abs(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    # Pad so dilation is not clipped by the crop border
    pad = abs(radius) + 1
    padded = cv2.copyMakeBorder(
        digit_image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )

    if radius > 0:
        return cv2.dilate(padded, kernel)

    eroded = cv2.erode(padded, kernel)

    # Never erode a digit away completely
    if np.count_nonzero(eroded) < 0.3 * np.count_nonzero(padded):
        return padded

    return eroded


def prepare_digit(digit_image):
    """
    Convert a cropped digit into an MNIST-like 28x28 input.

    Mirrors how MNIST itself was built: the digit is fitted into a 20x20
    box (keeping its aspect ratio, anti-aliased), then placed in a 28x28
    image so that its centre of mass sits at the centre.

    Args:
        digit_image: Binary image with white digit on black background.

    Returns:
        NumPy array with shape (784, 1).
    """

    height, width = digit_image.shape

    if height == 0 or width == 0:
        return None

    # Make the stroke width match MNIST, then re-crop tightly
    digit_image = normalize_stroke(
        digit_image, 20.0 / max(height, width)
    )

    ys, xs = np.nonzero(digit_image)

    if len(xs) == 0:
        return None

    digit_image = digit_image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = digit_image.shape

    # Fit into a 20x20 box, preserving aspect ratio
    scale = 20.0 / max(height, width)

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cv2.resize(
        digit_image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Place in a 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.float32)

    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized / 255.0

    # Shift so the centre of mass is at the image centre (like MNIST)
    total = canvas.sum()

    if total > 0:
        rows, cols = np.indices(canvas.shape)
        cy = (rows * canvas).sum() / total
        cx = (cols * canvas).sum() / total

        shift = np.float32([[1, 0, 14.0 - cx], [0, 1, 14.0 - cy]])
        canvas = cv2.warpAffine(
            canvas, shift, (28, 28),
            flags=cv2.INTER_LINEAR,
            borderValue=0
        )

    return np.clip(canvas, 0.0, 1.0).reshape(784, 1)


def preprocess_image(image):
    """
    Convert the original image into a binary image.

    Dark handwriting becomes white foreground.
    Background becomes black.
    """

    # Convert BGR to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # Adaptive-independent Otsu thresholding
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return binary


def find_digit_contours(binary):
    """
    Detect connected handwritten components.
    """

    contours, _ = cv2.findContours(
        binary.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours


def group_fragments(contours):
    """
    Group contours that belong to the same digit.

    Digits written with more than one stroke (a "5" with a detached top
    bar, a "4" drawn in two strokes, ...) produce several contours that sit
    above each other. Fragments that overlap strongly in x and are close
    vertically are merged into one group.

    Returns a list of (box, [contours]) tuples.
    """

    groups = [
        (cv2.boundingRect(contour), [contour])
        for contour in contours
    ]

    merged = True

    while merged:
        merged = False

        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):

                (ax, ay, aw, ah), a_items = groups[i]
                (bx, by, bw, bh), b_items = groups[j]

                overlap = min(ax + aw, bx + bw) - max(ax, bx)

                if overlap <= 0 or overlap / min(aw, bw) < 0.6:
                    continue

                vertical_gap = max(ay, by) - min(ay + ah, by + bh)

                if vertical_gap > 0.4 * max(ah, bh):
                    continue

                x = min(ax, bx)
                y = min(ay, by)
                box = (
                    x,
                    y,
                    max(ax + aw, bx + bw) - x,
                    max(ay + ah, by + bh) - y
                )

                groups[i] = (box, a_items + b_items)
                del groups[j]
                merged = True
                break

            if merged:
                break

    return groups


def detect_digits(image, model):
    """
    Detect handwritten digits and draw predictions.

    Args:
        image: Original image in OpenCV BGR format.
        model: Loaded NeuralNetwork instance.

    Returns:
        annotated_image: Original image with green boxes and labels.
        detections: List containing digit, confidence, probabilities,
                    bounding box and the 28x28 network input.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    original = image.copy()

    # Step 1: Preprocess image
    binary = preprocess_image(original)

    # Step 2: Find contours, drop tiny specks, merge multi-stroke digits
    contours = [
        contour
        for contour in find_digit_contours(binary)
        if cv2.contourArea(contour) >= 15
    ]

    groups = group_fragments(contours)

    detections = []

    # Step 3: Process each detected digit
    for (x, y, w, h), members in groups:

        if w < 3 or h < 5:
            continue

        # Keep only the pixels that belong to this digit's contours, so
        # pieces of neighbouring digits inside the box are ignored.
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, members, -1, 255, thickness=cv2.FILLED)

        digit_crop = cv2.bitwise_and(binary, mask)[
            y:y + h,
            x:x + w
        ]

        # Prepare digit for neural network
        prepared_digit = prepare_digit(digit_crop)

        if prepared_digit is None:
            continue

        # Predict using our trained NumPy model
        predicted_digit, confidence, probabilities = predict_image(
            model,
            prepared_digit
        )

        detections.append({
            "digit": predicted_digit,
            "confidence": confidence,
            "probabilities": probabilities.flatten(),
            "box": (x, y, w, h),
            "input": prepared_digit.reshape(28, 28)
        })

    # Step 4: Sort digits from left to right
    detections.sort(
        key=lambda item: item["box"][0]
    )

    # Step 5: Draw bounding boxes and labels, scaled to the image size
    scale = max(1.0, max(original.shape[:2]) / 700.0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55 * scale
    thickness = max(2, int(round(2 * scale)))
    text_thickness = max(1, int(round(1.5 * scale)))
    padding = int(round(4 * scale))

    for detection in detections:

        x, y, w, h = detection["box"]

        label = f"{detection['digit']} {detection['confidence']:.0%}"

        # Green bounding box
        cv2.rectangle(
            original,
            (x, y),
            (x + w, y + h),
            (60, 200, 60),
            thickness
        )

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            text_thickness
        )

        box_w = text_w + 2 * padding
        box_h = text_h + baseline + 2 * padding

        # Centre the label over the bounding box, kept inside the image
        left = x + w // 2 - box_w // 2
        left = min(max(0, left), max(0, original.shape[1] - box_w))

        top = y - thickness - box_h
        if top < 0:
            top = y + h + thickness          # no room above: put it below

        # Label background
        cv2.rectangle(
            original,
            (left, top),
            (left + box_w, top + box_h),
            (40, 140, 40),
            -1
        )

        # White prediction text
        cv2.putText(
            original,
            label,
            (left + padding, top + padding + text_h),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA
        )

    return original, detections
