import cv2
import numpy as np


def find_template_angle(
    source: np.ndarray,
    template: np.ndarray
) -> np.float32:
    """
    Find the clockwise rotation of a template within a source image.

    Parameters
    ----------
    source : np.ndarray
        Source image containing the rotated template.

    template : np.ndarray
        Reference template image oriented toward north.

    Returns
    -------
    np.float32
        Clockwise rotation angle in degrees within [0, 360).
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

    corners = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float64)

    template_mask = np.ones((h, w), dtype=np.float32)

    def rotate_template(angle: float):
        """Rotate the template without clipping its contents."""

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

        # Exclude interpolated pixels along the template boundary.
        mask = (mask >= 0.999).astype(np.uint8)

        # Remove unnecessary empty borders.
        x, y, bw, bh = cv2.boundingRect(mask)

        return (
            rotated[y:y + bh, x:x + bw],
            mask[y:y + bh, x:x + bw]
        )

    def subpixel_peak(
        response: np.ndarray,
        x: int,
        y: int
    ) -> float:
        """Estimate the correlation peak using quadratic fitting."""

        peak = float(response[y, x])

        for left, right in (
            (
                response[y, x - 1],
                response[y, x + 1]
            ) if 0 < x < response.shape[1] - 1 else (peak, peak),

            (
                response[y - 1, x],
                response[y + 1, x]
            ) if 0 < y < response.shape[0] - 1 else (peak, peak)
        ):
            if not np.isfinite([left, right]).all():
                continue

            curvature = float(left + right - 2.0 * peak)

            if curvature < -1e-8:
                offset = float(left - right) / (2.0 * curvature)

                if abs(offset) <= 0.5:
                    peak_increment = -0.5 * curvature * offset**2
                    # Accumulate after fitting around the original peak.
                    yield_increment = peak_increment
                else:
                    yield_increment = 0.0

                # Store each axis correction independently.
                if "corrections" not in locals():
                    corrections = []

                corrections.append(yield_increment)

        return peak + sum(locals().get("corrections", []))

    def evaluate_angle(angle: float) -> float:
        """Evaluate the best template match at a given angle."""

        rotated, mask = rotate_template(angle % 360.0)

        rh, rw = rotated.shape[:2]

        if rh > sh or rw > sw or np.count_nonzero(mask) < 9:
            return -np.inf

        _, std = cv2.meanStdDev(rotated, mask=mask)

        if np.linalg.norm(std) < 1e-6:
            return -np.inf

        response = cv2.matchTemplate(
            source,
            rotated,
            cv2.TM_CCOEFF_NORMED,
            mask=mask
        )

        # Remove invalid correlations caused by zero-variance regions
        # or numerical instability.
        invalid = (
            ~np.isfinite(response)
            | (np.abs(response) > 1.001)
        )

        response[invalid] = -np.inf

        _, maximum, _, location = cv2.minMaxLoc(response)

        if not np.isfinite(maximum):
            return -np.inf

        return subpixel_peak(response, *location)

    # Determine the initial angular step from the template radius.
    # Limit movement at the outermost corner to approximately 2 pixels.
    radius = np.hypot(w - 1, h - 1) / 2.0

    angular_step = min(3.0, np.degrees(2.0 / radius))

    sample_count = int(np.ceil(360.0 / angular_step))
    angular_step = 360.0 / sample_count

    # Perform a global angular search.
    best_angle = 0.0
    best_score = -np.inf

    for angle in np.arange(sample_count) * angular_step:
        score = evaluate_angle(angle)

        if score > best_score:
            best_score = score
            best_angle = angle

    if not np.isfinite(best_score):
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
            score = evaluate_angle(angle)

            if score > best_score:
                best_score = score
                best_angle = angle

    result = np.float32(best_angle % 360.0)

    # Prevent floating-point rounding from producing 360 degrees.
    return result if result < 360.0 else np.float32(0.0)

if __name__ == "__main__":
    source = cv2.imread("source.png")
    template = cv2.imread("template.png")

    angle = find_template_angle(source, template)

    print(f"Rotation: {angle:.4f}°")
    print(type(angle))