import cv2
import numpy as np


import cv2
import numpy as np


def find_template_angle(
    source: np.ndarray,
    template: np.ndarray
) -> tuple[np.float32, np.ndarray]:
    """
    Find the rotation angle and oriented bounding box of a template
    within a source image.

    Parameters
    ----------
    source : np.ndarray
        Source image containing the rotated template.

    template : np.ndarray
        Reference template image oriented toward north.

    Returns
    -------
    angle : np.float32
        Clockwise rotation angle in degrees within [0, 360).

    bounding_box : np.ndarray
        Four bounding box corner coordinates with shape (4, 2)
        and dtype np.float32.
    """

    def prepare_image(image: np.ndarray) -> np.ndarray:
        """Convert an image to normalized floating-point format."""

        image = image.astype(np.float32)

        if image.ndim == 3:
            if image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            elif image.shape[2] == 1:
                image = image[:, :, 0]

        if not np.isfinite(image).all():
            raise ValueError("Image contains non-finite values.")

        return cv2.normalize(
            image, None, 0.0, 1.0, cv2.NORM_MINMAX
        )

    source = prepare_image(source)
    template = prepare_image(template)

    # Convert both images to grayscale if their formats differ.
    if source.ndim != template.ndim:
        if source.ndim == 3:
            source = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)

        if template.ndim == 3:
            template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    h, w = template.shape[:2]
    sh, sw = source.shape[:2]

    if min(h, w) < 3:
        raise ValueError("Template dimensions are too small.")

    _, std = cv2.meanStdDev(template)

    if np.linalg.norm(std) < 1e-6:
        raise ValueError("Template contains insufficient variation.")

    center = ((w - 1) / 2.0, (h - 1) / 2.0)

    # Original template corners in clockwise order.
    corners = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float64)

    template_mask = np.ones((h, w), dtype=np.float32)

    def rotate_template(
        angle: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rotate the template and retain its transformation matrix."""

        matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)

        rotated_corners = (
            corners @ matrix[:, :2].T + matrix[:, 2]
        )

        lower = np.floor(rotated_corners.min(axis=0))
        upper = np.ceil(rotated_corners.max(axis=0))

        size = tuple((upper - lower + 1).astype(int))

        matrix[:, 2] -= lower

        rotated = cv2.warpAffine(
            template,
            matrix,
            size,
            flags=cv2.INTER_LINEAR
        )

        mask = cv2.warpAffine(
            template_mask,
            matrix,
            size,
            flags=cv2.INTER_LINEAR
        )

        # Exclude partially interpolated boundary pixels.
        mask = (mask >= 0.999).astype(np.uint8)

        # Remove unnecessary empty borders.
        x, y, bw, bh = cv2.boundingRect(mask)

        rotated = rotated[y:y + bh, x:x + bw]
        mask = mask[y:y + bh, x:x + bw]

        # Account for the translation introduced by cropping.
        matrix[:, 2] -= (x, y)

        return rotated, mask, matrix

    def subpixel_peak(
        response: np.ndarray,
        x: int,
        y: int
    ) -> tuple[float, float, float]:
        """
        Estimate the subpixel position and value of a correlation
        peak using quadratic interpolation.
        """

        peak = float(response[y, x])

        dx = 0.0
        dy = 0.0
        improvement = 0.0

        def interpolate(left: float, right: float):
            if not np.isfinite([left, right]).all():
                return 0.0, 0.0

            curvature = left + right - 2.0 * peak

            if curvature >= -1e-8:
                return 0.0, 0.0

            offset = (left - right) / (2.0 * curvature)

            if abs(offset) > 0.5:
                return 0.0, 0.0

            increment = -0.5 * curvature * offset**2

            return offset, increment

        # Horizontal interpolation.
        if 0 < x < response.shape[1] - 1:
            dx, increment = interpolate(
                float(response[y, x - 1]),
                float(response[y, x + 1])
            )

            improvement += increment

        # Vertical interpolation.
        if 0 < y < response.shape[0] - 1:
            dy, increment = interpolate(
                float(response[y - 1, x]),
                float(response[y + 1, x])
            )

            improvement += increment

        return peak + improvement, x + dx, y + dy

    def evaluate_angle(
        angle: float
    ) -> tuple[float, np.ndarray | None]:
        """Evaluate the correlation and bounding box at an angle."""

        rotated, mask, matrix = rotate_template(angle % 360.0)

        rh, rw = rotated.shape[:2]

        if rh > sh or rw > sw or np.count_nonzero(mask) < 9:
            return -np.inf, None

        _, std = cv2.meanStdDev(rotated, mask=mask)

        if np.linalg.norm(std) < 1e-6:
            return -np.inf, None

        response = cv2.matchTemplate(
            source,
            rotated,
            cv2.TM_CCOEFF_NORMED,
            mask=mask
        )

        # Remove invalid correlations.
        invalid = (
            ~np.isfinite(response)
            | (np.abs(response) > 1.001)
        )

        response[invalid] = -np.inf

        _, maximum, _, location = cv2.minMaxLoc(response)

        if not np.isfinite(maximum):
            return -np.inf, None

        # Estimate the subpixel position of the template.
        score, x, y = subpixel_peak(response, *location)

        # Incorporate the detected position into the transformation.
        matrix[:, 2] += (x, y)

        # Transform the original corners into source coordinates.
        bounding_box = (
            corners @ matrix[:, :2].T + matrix[:, 2]
        )

        return score, bounding_box.astype(np.float32)

    # Determine the initial angular sampling interval.
    radius = np.hypot(w - 1, h - 1) / 2.0

    angular_step = min(3.0, np.degrees(2.0 / radius))

    sample_count = int(np.ceil(360.0 / angular_step))
    angular_step = 360.0 / sample_count

    best_angle = 0.0
    best_score = -np.inf
    best_bounding_box = None

    # Perform a global angular search.
    for angle in np.arange(sample_count) * angular_step:
        score, bounding_box = evaluate_angle(angle)

        if score > best_score:
            best_score = score
            best_angle = angle
            best_bounding_box = bounding_box

    if best_bounding_box is None:
        raise ValueError("No valid template match was found.")

    # Progressively refine the angular estimate.
    while angular_step > 0.01:
        search_radius = angular_step
        angular_step /= 10.0

        candidates = best_angle + np.linspace(
            -search_radius,
            search_radius,
            21
        )

        for angle in candidates:
            score, bounding_box = evaluate_angle(angle)

            if score > best_score:
                best_score = score
                best_angle = angle
                best_bounding_box = bounding_box

    # Normalize the resulting angle.
    best_angle = np.float32(best_angle % 360.0)

    if best_angle >= 360.0:
        best_angle = np.float32(0.0)

    return best_angle, best_bounding_box

import cv2
import numpy as np


def draw_rotated_bounding_box(
    source: np.ndarray,
    bounding_box: np.ndarray,
    angle: np.float32,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_center_line: bool = True,
    show_angle: bool = True,
    line_extension: float = 15.0,
    font_scale: float = 0.5
) -> np.ndarray:
    """
    Draw an oriented bounding box with an optional orientation
    line and rotation angle.

    Parameters
    ----------
    source : np.ndarray
        Source image.

    bounding_box : np.ndarray
        Four ordered bounding box corners with shape (4, 2).

    angle : np.float32
        Clockwise rotation angle in degrees.

    color : tuple[int, int, int]
        Drawing color in BGR format.

    thickness : int
        Line thickness in pixels.

    show_center_line : bool
        Draw the orientation line.

    show_angle : bool
        Display the rotation angle.

    line_extension : float
        Distance in pixels to extend the orientation line
        beyond the bounding box.

    font_scale : float
        Rotation angle text size.

    Returns
    -------
    np.ndarray
        Annotated copy of the source image.
    """

    result = source.copy()

    if result.ndim == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    bounding_box = np.asarray(bounding_box, dtype=np.float32)

    # Calculate the center of the bounding box.
    center = np.mean(bounding_box, axis=0)

    # Calculate the midpoint of the rotated top edge.
    top_center = (bounding_box[0] + bounding_box[1]) / 2.0

    # Calculate the orientation unit vector.
    direction = top_center - center
    length = np.linalg.norm(direction)

    if length == 0:
        raise ValueError("Degenerate bounding box.")

    direction /= length

    # Calculate the extended endpoint.
    endpoint = top_center + direction * line_extension

    def point(coordinates: np.ndarray) -> tuple[int, int]:
        return tuple(map(int, np.round(coordinates)))

    # Draw the rotated bounding box.
    cv2.polylines(
        result,
        [np.round(bounding_box).astype(np.int32)],
        isClosed=True,
        color=color,
        thickness=thickness,
        lineType=cv2.LINE_AA
    )

    # Draw the orientation line.
    if show_center_line:
        cv2.line(
            result,
            point(center),
            point(endpoint),
            color=color,
            thickness=thickness,
            lineType=cv2.LINE_AA
        )

    # Draw the rotation angle.
    if show_angle:
        text = f"{float(angle) % 360.0:.2f} deg"

        font = cv2.FONT_HERSHEY_SIMPLEX

        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness
        )

        # Position the text beyond the orientation line.
        anchor = endpoint if show_center_line else top_center
        text_center = anchor + direction * 12.0

        x = int(text_center[0] - text_width / 2)
        y = int(text_center[1] + text_height / 2)

        # Keep the text within the image boundaries.
        x = max(0, min(x, result.shape[1] - text_width - 1))
        y = max(text_height, min(y, result.shape[0] - baseline - 1))

        cv2.putText(
            result,
            text,
            (x, y),
            font,
            font_scale,
            color,
            thickness,
            lineType=cv2.LINE_AA
        )

    return result

if __name__ == "__main__":

    source = cv2.imread("source.png")
    template = cv2.imread("template.png")

    angle, bounding_box = find_template_angle(source, template)

    result = draw_rotated_bounding_box(source, bounding_box)

    print(f"Angle: {angle:.4f}°")
    print(f"Bounding box:\n{bounding_box}")

    cv2.imshow("Detected Symbol", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()