import cv2
import numpy as np

from dataclasses import dataclass
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor


def find_template_angle(
    source: np.ndarray,
    template: np.ndarray,
    *,
    pyramid_levels: int = 3,
    min_template_size: int = 32,
    angular_precision: float = 0.01,
    beam_width: int = 6,
    workers: int = 1,
    fallback_score: float = 0.85,
    verify_global: bool = False,
    grayscale: bool = False
) -> tuple[np.float32, np.ndarray]:
    """
    Locate a rotated template within a source image.

    Parameters
    ----------
    source : np.ndarray
        Source image containing the rotated template.

    template : np.ndarray
        Reference template image oriented toward north.

    pyramid_levels : int
        Maximum number of image pyramid levels.

    min_template_size : int
        Minimum template dimension permitted during downsampling.

    angular_precision : float
        Target angular search interval in degrees.

    beam_width : int
        Number of distinct candidate poses retained during refinement.

    workers : int
        Number of threads used for parallel angular evaluations.

    fallback_score : float
        Correlation score below which a full-resolution global
        search is performed.

    verify_global : bool
        Always perform an additional full-resolution global search.

    grayscale : bool
        Convert both images to grayscale before matching.

    Returns
    -------
    angle : np.float32
        Clockwise rotation angle in degrees within [0, 360).

    bounding_box : np.ndarray
        Oriented bounding box coordinates with shape (4, 2)
        and dtype np.float32.
    """

    # --------------------------------------------------------------
    # Input validation
    # --------------------------------------------------------------

    if pyramid_levels < 1:
        raise ValueError("pyramid_levels must be at least 1.")

    if min_template_size < 3:
        raise ValueError("min_template_size must be at least 3.")

    if not 0.0 < angular_precision <= 1.0:
        raise ValueError("Invalid angular_precision.")

    if beam_width < 1 or workers < 1:
        raise ValueError("beam_width and workers must be positive.")

    if not 0.0 <= fallback_score <= 1.0:
        raise ValueError("fallback_score must be between 0 and 1.")

    if source.size == 0 or template.size == 0:
        raise ValueError("Images cannot be empty.")

    # --------------------------------------------------------------
    # Candidate pose representation
    # --------------------------------------------------------------

    @dataclass
    class Pose:
        angle: float
        score: float
        bounding_box: np.ndarray

        @property
        def center(self) -> np.ndarray:
            return self.bounding_box.mean(axis=0)

    # --------------------------------------------------------------
    # Image preprocessing
    # --------------------------------------------------------------

    def prepare_image(image: np.ndarray) -> np.ndarray:

        image = image.astype(np.float32)

        if image.ndim == 3:
            channels = image.shape[2]

            if channels == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            elif channels == 1:
                image = image[:, :, 0]
            elif channels != 3:
                raise ValueError("Unsupported number of channels.")

        elif image.ndim != 2:
            raise ValueError("Unsupported image dimensions.")

        if not np.isfinite(image).all():
            raise ValueError("Image contains non-finite values.")

        return cv2.normalize(
            image,
            None,
            0.0,
            1.0,
            cv2.NORM_MINMAX
        )

    def to_grayscale(image: np.ndarray) -> np.ndarray:

        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        return image

    source = prepare_image(source)
    template = prepare_image(template)

    if grayscale or source.ndim != template.ndim:
        source = to_grayscale(source)
        template = to_grayscale(template)

    if min(template.shape[:2]) < 3:
        raise ValueError("Template dimensions are too small.")

    _, std = cv2.meanStdDev(template)

    if np.linalg.norm(std) < 1e-6:
        raise ValueError("Template contains insufficient variation.")

    # --------------------------------------------------------------
    # Construct adaptive image pyramids
    # --------------------------------------------------------------

    source_pyramid = [source]
    template_pyramid = [template]

    for _ in range(pyramid_levels - 1):

        h, w = template_pyramid[-1].shape[:2]

        if min((h + 1) // 2, (w + 1) // 2) < min_template_size:
            break

        smaller_template = cv2.pyrDown(template_pyramid[-1])

        _, std = cv2.meanStdDev(smaller_template)

        if np.linalg.norm(std) < 1e-6:
            break

        source_pyramid.append(
            cv2.pyrDown(source_pyramid[-1])
        )

        template_pyramid.append(smaller_template)

    # --------------------------------------------------------------
    # Geometric utility functions
    # --------------------------------------------------------------

    def normalize_angle(angle: float) -> float:
        return round(float(angle) % 360.0, 8) % 360.0

    def angle_distance(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    def template_radius(level: int) -> float:

        h, w = template_pyramid[level].shape[:2]

        return np.hypot(w - 1, h - 1) / 2.0

    def initial_angular_step(level: int) -> float:

        radius = template_radius(level)

        maximum_step = 5.0 if level > 0 else 3.0

        return min(
            maximum_step,
            np.degrees(2.0 / radius)
        )

    def template_corners(level: int) -> np.ndarray:

        h, w = template_pyramid[level].shape[:2]

        return np.array([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ], dtype=np.float64)

    # --------------------------------------------------------------
    # Cached template rotation
    # --------------------------------------------------------------

    @lru_cache(maxsize=32)
    def rotate_template(
        level: int,
        angle: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        image = template_pyramid[level]
        h, w = image.shape[:2]

        center = ((w - 1) / 2.0, (h - 1) / 2.0)

        corners = template_corners(level)

        matrix = cv2.getRotationMatrix2D(
            center,
            -angle,
            1.0
        )

        transformed = (
            corners @ matrix[:, :2].T + matrix[:, 2]
        )

        lower = np.floor(transformed.min(axis=0))
        upper = np.ceil(transformed.max(axis=0))

        size = tuple(map(int, upper - lower + 1))

        matrix[:, 2] -= lower

        rotated = cv2.warpAffine(
            image,
            matrix,
            size,
            flags=cv2.INTER_LINEAR
        )

        mask = cv2.warpAffine(
            np.ones((h, w), dtype=np.float32),
            matrix,
            size,
            flags=cv2.INTER_LINEAR
        )

        mask = (mask >= 0.999).astype(np.uint8)

        x, y, bw, bh = cv2.boundingRect(mask)

        rotated = rotated[y:y + bh, x:x + bw]
        mask = mask[y:y + bh, x:x + bw]

        matrix[:, 2] -= (x, y)

        return rotated, mask, matrix

    # --------------------------------------------------------------
    # Subpixel quadratic peak estimation
    # --------------------------------------------------------------

    def subpixel_peak(
        response: np.ndarray,
        x: int,
        y: int
    ) -> tuple[float, float, float]:

        peak = float(response[y, x])

        def interpolate(
            left: float,
            right: float
        ) -> tuple[float, float]:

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

        dx, dy = 0.0, 0.0
        improvement = 0.0

        if 0 < x < response.shape[1] - 1:

            dx, increment = interpolate(
                float(response[y, x - 1]),
                float(response[y, x + 1])
            )

            improvement += increment

        if 0 < y < response.shape[0] - 1:

            dy, increment = interpolate(
                float(response[y - 1, x]),
                float(response[y + 1, x])
            )

            improvement += increment

        return peak + improvement, x + dx, y + dy

    # --------------------------------------------------------------
    # Construct a local search region
    # --------------------------------------------------------------

    def get_search_region(
        pose: Pose,
        level: int,
        scale: float,
        angular_range: float
    ) -> tuple[int, int, int, int]:

        sh, sw = source_pyramid[level].shape[:2]
        th, tw = template_pyramid[level].shape[:2]

        bounding_box = pose.bounding_box * scale

        # Maximum displacement of a template corner due to rotation.
        displacement = (
            2.0
            * template_radius(level)
            * np.sin(
                np.radians(min(angular_range, 180.0)) / 2.0
            )
        )

        padding = int(np.ceil(
            displacement + max(8.0, 0.1 * min(th, tw))
        ))

        lower = np.floor(bounding_box.min(axis=0)).astype(int)
        upper = np.ceil(bounding_box.max(axis=0)).astype(int)

        return (
            max(0, lower[0] - padding),
            max(0, lower[1] - padding),
            min(sw, upper[0] + padding + 1),
            min(sh, upper[1] + padding + 1)
        )

    # --------------------------------------------------------------
    # Cached angular evaluation
    # --------------------------------------------------------------

    @lru_cache(maxsize=512)
    def evaluate_angle(
        level: int,
        angle: float,
        roi: tuple[int, int, int, int],
        peak_count: int = 1
    ) -> tuple[Pose, ...]:

        rotated, mask, matrix = rotate_template(level, angle)

        x0, y0, x1, y1 = roi

        region = source_pyramid[level][y0:y1, x0:x1]

        rh, rw = rotated.shape[:2]
        sh, sw = region.shape[:2]

        if (
            rh > sh
            or rw > sw
            or np.count_nonzero(mask) < 9
        ):
            return ()

        _, std = cv2.meanStdDev(rotated, mask=mask)

        if np.linalg.norm(std) < 1e-6:
            return ()

        response = cv2.matchTemplate(
            region,
            rotated,
            cv2.TM_CCOEFF_NORMED,
            mask=mask
        )

        invalid = (
            ~np.isfinite(response)
            | (np.abs(response) > 1.001)
        )

        response[invalid] = -np.inf

        corners = template_corners(level)
        candidates = []

        for _ in range(peak_count):

            _, maximum, _, location = cv2.minMaxLoc(response)

            if not np.isfinite(maximum):
                break

            score, x, y = subpixel_peak(
                response,
                *location
            )

            # Copy the matrix to preserve the cached rotation.
            transform = matrix.copy()

            # Convert ROI coordinates to image coordinates.
            transform[:, 2] += (x + x0, y + y0)

            bounding_box = (
                corners @ transform[:, :2].T
                + transform[:, 2]
            ).astype(np.float32)

            candidates.append(
                Pose(angle, score, bounding_box)
            )

            # Suppress the neighborhood of the detected peak.
            # This allows additional spatial candidates to be found.
            px, py = location

            suppression = max(2, min(rh, rw) // 4)

            response[
                max(0, py - suppression):
                min(response.shape[0], py + suppression + 1),

                max(0, px - suppression):
                min(response.shape[1], px + suppression + 1)
            ] = -np.inf

        return tuple(candidates)

    # --------------------------------------------------------------
    # Retain distinct high-scoring candidates
    # --------------------------------------------------------------

    def select_candidates(
        candidates: list[Pose],
        level: int,
        angular_step: float
    ) -> list[Pose]:

        h, w = template_pyramid[level].shape[:2]

        spatial_threshold = max(2.0, 0.2 * min(h, w))

        angular_threshold = max(0.5, 2.0 * angular_step)

        selected = []

        for candidate in sorted(
            candidates,
            key=lambda pose: pose.score,
            reverse=True
        ):

            redundant = any(
                np.linalg.norm(candidate.center - other.center)
                < spatial_threshold

                and angle_distance(candidate.angle, other.angle)
                < angular_threshold

                for other in selected
            )

            if not redundant:
                selected.append(candidate)

            if len(selected) >= beam_width:
                break

        return selected

    # --------------------------------------------------------------
    # Parallel evaluation helper
    # --------------------------------------------------------------

    with ThreadPoolExecutor(max_workers=workers) as executor:

        def evaluate_jobs(jobs: list) -> list[Pose]:

            # Remove identical evaluations before submission.
            jobs = list(dict.fromkeys(jobs))

            def execute(job):
                return evaluate_angle(*job)

            if workers == 1:
                results = map(execute, jobs)
            else:
                results = executor.map(execute, jobs)

            return [
                pose
                for result in results
                for pose in result
            ]

        # ----------------------------------------------------------
        # Full-image global angular search
        # ----------------------------------------------------------

        def global_search(
            level: int
        ) -> tuple[list[Pose], float]:

            sh, sw = source_pyramid[level].shape[:2]

            step = initial_angular_step(level)

            count = int(np.ceil(360.0 / step))
            step = 360.0 / count

            roi = (0, 0, sw, sh)

            jobs = [
                (
                    level,
                    normalize_angle(angle),
                    roi,
                    min(3, beam_width)
                )

                for angle in np.arange(count) * step
            ]

            candidates = evaluate_jobs(jobs)

            return (
                select_candidates(candidates, level, step),
                step
            )

        # ----------------------------------------------------------
        # Local angular and spatial refinement
        # ----------------------------------------------------------

        def local_search(
            poses: list[Pose],
            level: int,
            scale: float,
            angular_range: float,
            angular_step: float
        ) -> list[Pose]:

            jobs = []

            count = max(
                1,
                int(np.ceil(angular_range / angular_step))
            )

            offsets = np.linspace(
                -angular_range,
                angular_range,
                2 * count + 1
            )

            for pose in poses:

                roi = get_search_region(
                    pose,
                    level,
                    scale,
                    angular_range
                )

                for offset in offsets:

                    angle = normalize_angle(
                        pose.angle + offset
                    )

                    jobs.append(
                        (level, angle, roi, 1)
                    )

            candidates = evaluate_jobs(jobs)

            return select_candidates(
                candidates,
                level,
                angular_step
            )

        # ----------------------------------------------------------
        # Fine angular refinement at full resolution
        # ----------------------------------------------------------

        def fine_search(
            poses: list[Pose],
            step: float
        ) -> list[Pose]:

            while poses and step > angular_precision:

                angular_range = step

                step = max(
                    angular_precision,
                    step / 5.0
                )

                refined = local_search(
                    poses=poses,
                    level=0,
                    scale=1.0,
                    angular_range=angular_range,
                    angular_step=step
                )

                # Preserve existing full-resolution candidates in
                # case the refined search produces a lower score.
                poses = select_candidates(
                    poses + refined,
                    level=0,
                    angular_step=step
                )

            return poses

        # ----------------------------------------------------------
        # Coarse-to-fine pyramid search
        # ----------------------------------------------------------

        level = len(source_pyramid) - 1

        full_global_searched = level == 0

        poses, step = global_search(level)

        while poses and level > 0:

            level -= 1

            angular_range = 2.0 * step

            step = min(
                step / 2.0,
                initial_angular_step(level)
            )

            poses = local_search(
                poses=poses,
                level=level,
                scale=2.0,
                angular_range=angular_range,
                angular_step=step
            )

        if poses and level == 0:
            poses = fine_search(poses, step)
        else:
            poses = []

        # ----------------------------------------------------------
        # Full-resolution verification or fallback
        # ----------------------------------------------------------

        requires_fallback = (
            not poses
            or poses[0].score < fallback_score
        )

        if (
            not full_global_searched
            and (verify_global or requires_fallback)
        ):

            fallback_poses, fallback_step = global_search(0)

            fallback_poses = fine_search(
                fallback_poses,
                fallback_step
            )

            poses = select_candidates(
                poses + fallback_poses,
                level=0,
                angular_step=angular_precision
            )

        if not poses:
            raise ValueError("No valid template match was found.")

    # --------------------------------------------------------------
    # Continuous angular interpolation
    # --------------------------------------------------------------

    def refine_angle(pose: Pose) -> Pose:

        step = angular_precision

        roi = get_search_region(
            pose,
            level=0,
            scale=1.0,
            angular_range=2.0 * step
        )

        left = evaluate_angle(
            0,
            normalize_angle(pose.angle - step),
            roi
        )

        middle = evaluate_angle(
            0,
            normalize_angle(pose.angle),
            roi
        )

        right = evaluate_angle(
            0,
            normalize_angle(pose.angle + step),
            roi
        )

        if not left or not middle or not right:
            return pose

        left, middle, right = left[0], middle[0], right[0]

        curvature = (
            left.score
            + right.score
            - 2.0 * middle.score
        )

        candidates = [pose, left, middle, right]

        if curvature < -1e-10:

            offset = (
                0.5
                * (left.score - right.score)
                / curvature
            )

            if abs(offset) <= 1.0:

                refined_angle = normalize_angle(
                    middle.angle + offset * step
                )

                candidates.extend(
                    evaluate_angle(
                        0,
                        refined_angle,
                        roi
                    )
                )

        return max(
            candidates,
            key=lambda candidate: candidate.score
        )

    best_pose = max(
        (refine_angle(pose) for pose in poses),
        key=lambda pose: pose.score
    )

    # --------------------------------------------------------------
    # Format the final result
    # --------------------------------------------------------------

    angle = np.float32(best_pose.angle % 360.0)

    if angle >= 360.0:
        angle = np.float32(0.0)

    bounding_box = best_pose.bounding_box.astype(np.float32)

    return angle, bounding_box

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

import numpy as np
from pathlib import Path


def save_obb(
    source: np.ndarray,
    bounding_box: np.ndarray,
    file_path: str | Path,
    class_id: int = 0,
    append: bool = False
) -> None:
    """
    Save an oriented bounding box in Ultralytics YOLO OBB format.

    Parameters
    ----------
    source : np.ndarray
        Original source image.

    bounding_box : np.ndarray
        Four ordered corner coordinates with shape (4, 2).

    file_path : str | Path
        Destination annotation text file.

    class_id : int
        Zero-based object class index.

    append : bool
        Append to an existing annotation file instead of overwriting.
    """

    bounding_box = np.asarray(bounding_box, dtype=np.float64)

    if bounding_box.shape != (4, 2):
        raise ValueError("Bounding box must have shape (4, 2).")

    if not np.isfinite(bounding_box).all():
        raise ValueError("Bounding box contains invalid coordinates.")

    if not isinstance(class_id, (int, np.integer)) or class_id < 0:
        raise ValueError("Class ID must be a non-negative integer.")

    height, width = source.shape[:2]

    if height == 0 or width == 0:
        raise ValueError("Source image cannot be empty.")

    # Normalize coordinates relative to the source image dimensions.
    normalized = bounding_box / np.array([width, height])

    # Validate normalized coordinates.
    if np.any(normalized < 0.0) or np.any(normalized > 1.0):
        raise ValueError("Bounding box extends outside the source image.")

    # Convert the coordinates to Ultralytics OBB text format.
    coordinates = " ".join(
        f"{value:.8f}" for value in normalized.flatten()
    )

    line = f"{class_id} {coordinates}\n"

    # Create the destination directory if it does not exist.
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Write or append the annotation.
    with file_path.open("a" if append else "w", encoding="utf-8") as file:
        file.write(line)


''' 
Max accuracy:
    pyramid_levels=3
    angular_precision=0.01
    beam_width=10
    workers=4
    verify_global=True
    grayscale=False
'''

'''
Balanced Performance:
    pyramid_levels=3
    angular_precision=0.01
    beam_width=6
    workers=4
    verify_global=False
    grayscale=False
'''

'''
Maximum Speed:
    pyramid_levels=4
    angular_precision=0.1
    beam_width=2
    workers=4
    verify_global=False
    grayscale=True
'''
if __name__ == "__main__":

    source = cv2.imread("source.png")
    template = cv2.imread("template.png")

    angle, bounding_box = find_template_angle(
        source,
        template,
        pyramid_levels=3,
        min_template_size=32,
        angular_precision=0.01,
        beam_width=6,
        workers=4,
        fallback_score=0.85,
        verify_global=False,
        grayscale=False
    )

    result = draw_rotated_bounding_box(
        source,
        bounding_box,
        angle        
    )

    save_obb(
        source=source,
        bounding_box=bounding_box,
        file_path="labels/symbol.txt",
        class_id=0
    )

    print(f"Angle: {angle:.4f}°")
    print(f"Bounding box:\n{bounding_box}")

    cv2.imshow("Detected Symbol", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()