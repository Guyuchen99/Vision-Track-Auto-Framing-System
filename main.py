import os
import subprocess
import cv2 as cv
import numpy as np
import face_recognition


def get_reference_face_encoding(reference_image_path: str):
    reference_image = face_recognition.load_image_file(reference_image_path)

    return face_recognition.face_encodings(reference_image)[0]


def smooth_coordinates(coordinates: list, window_size: int = 30):
    left_padding_size = window_size // 2
    right_padding_size = window_size - 1 - left_padding_size

    padded_coordinates = np.pad(
        coordinates, (left_padding_size, right_padding_size), mode="edge"
    )

    averaging_kernel = np.ones(window_size) / window_size

    smoothed_coordinates = np.convolve(
        padded_coordinates, averaging_kernel, mode="valid"
    )

    return smoothed_coordinates


SCENE_CUT_THRESHOLD = 25.0


def auto_reframe_with_face_tracking(
    reference_image_path: str, input_video_path: str, output_video_path: str
):
    temp_video_path = "/tmp/temp_silent_video.mp4"

    try:
        cap = cv.VideoCapture(input_video_path)
        fps = cap.get(cv.CAP_PROP_FPS)
        video_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        target_video_width = int(video_height * (9 / 16))

        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        out = cv.VideoWriter(
            temp_video_path, fourcc, fps, (target_video_width, video_height)
        )

        reference_face_encoding = get_reference_face_encoding(reference_image_path)

        center_x_history = []

        last_known_x = video_width // 2
        is_locked_on = False
        frame_count = 0

        tracker = None
        previous_gray_frame = None

        print("NOTE: Analyzing face positions...")

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

            if previous_gray_frame is not None:
                frame_difference = cv.absdiff(gray_frame, previous_gray_frame).mean()

                if frame_difference > SCENE_CUT_THRESHOLD:
                    print(
                        f"NOTE: Scene cut detected at frame {frame_count}!!! Resetting tracker..."
                    )
                    tracker = None
                    is_locked_on = False

            previous_gray_frame = gray_frame

            if not is_locked_on:
                print(f"NOTE: Searching for target face on frame {frame_count}...")

                rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

                face_locations = face_recognition.face_locations(img=rgb_frame)
                face_encodings = face_recognition.face_encodings(
                    face_image=rgb_frame, known_face_locations=face_locations
                )

                matched_faces = []

                for (top, right, bottom, left), face_encoding in zip(
                    face_locations, face_encodings
                ):
                    matches = face_recognition.compare_faces(
                        known_face_encodings=[reference_face_encoding],
                        face_encoding_to_check=face_encoding,
                        tolerance=0.60,
                    )

                    if matches[0]:
                        x, y = left, top
                        bounding_box_width = right - left
                        bounding_box_height = bottom - top

                        matched_faces.append(
                            (x, y, bounding_box_width, bounding_box_height)
                        )

                if len(matched_faces) == 1:
                    x, y, bounding_box_width, bounding_box_height = matched_faces[0]

                    tracker = cv.TrackerCSRT.create()
                    tracker.init(frame, (x, y, bounding_box_width, bounding_box_height))

                    is_locked_on = True
                    last_known_x = x + (bounding_box_width // 2)

                    print(f"NOTE: Locked onto face at frame {frame_count}")

                elif len(matched_faces) > 1:
                    print(
                        f"WARNING: Skipping frame {frame_count}. Found {len(matched_faces)} ambiguous face matches"
                    )

            else:
                success, bounding_box = tracker.update(frame)

                if success:
                    x, y, bounding_box_width, bounding_box_height = map(
                        int, bounding_box
                    )

                    last_known_x = x + (bounding_box_width // 2)

                else:
                    print(
                        f"WARNING: Face tracking lost on frame {frame_count}. Falling back..."
                    )
                    is_locked_on = False

            center_x_history.append(last_known_x)
        cap.release()

        print("NOTE: Generating cropped video based on identified face positions...")

        cap = cv.VideoCapture(input_video_path)

        smoothed_center_x_history = smooth_coordinates(center_x_history, window_size=30)

        frame_index = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            center_x = int(smoothed_center_x_history[frame_index])

            start_x = max(0, center_x - (target_video_width // 2))
            end_x = start_x + target_video_width

            if end_x > video_width:
                end_x = video_width
                start_x = video_width - target_video_width

            cropped_frame = frame[:, start_x:end_x]

            out.write(cropped_frame)

            frame_index += 1

        cap.release()
        out.release()

        print("NOTE: Merging audio with FFmpeg...")

        command = [
            "ffmpeg",
            "-hide_banner",  # Hide ffmpeg startup banner
            "-loglevel",
            "error",  # Hide all logs except for errors
            "-y",  # Overwrite output file if it already exists
            "-i",
            input_video_path,
            "-i",
            temp_video_path,
            "-c:v",
            "libx264",  # Encode video with H.264 codec
            "-c:a",
            "aac",  # Encode audio to AAC for compatibility
            "-b:a",
            "192k",  # Specify audio bitrate of 192 kbps
            "-ar",
            "48000",  # Specify audio sample rate of 48 kHz
            "-preset",
            "medium",  # Specify medium encoding speed
            "-crf",
            "22",  # Specify high video quality
            "-map",
            "1:v:0",  # Use video from temp video path
            "-map",
            "0:a:0",  # Use audio from input video path
            output_video_path,
        ]

        subprocess.run(command, capture_output=True, text=True, check=True)

        print(
            f"NOTE: Successfully finished auto_reframe_with_face_recognition and saved output to {output_video_path}"
        )

    except Exception as e:
        print(f"ERROR: Failed in auto_reframe_with_face_recognition: {e}")

    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
            print(f"NOTE: Successfully deleted video from {temp_video_path}")


if __name__ == "__main__":
    person = "Benjamin_Jake_Cox"

    reference_image_path = (
        f"/Users/yuchengu/Desktop/AutoReframe/videos/{person}_reference_face.png"
    )

    input_video_path = f"/Users/yuchengu/Desktop/AutoReframe/videos/{person}.mp4"

    output_video_path = (
        f"/Users/yuchengu/Desktop/AutoReframe/videos/{person}_portrait.mp4"
    )

    auto_reframe_with_face_tracking(
        reference_image_path, input_video_path, output_video_path
    )


# Auto Reframe with Face Tracking with Bounding Box Display -------------------------
import os
import subprocess
import cv2 as cv
import numpy as np
import face_recognition


def get_reference_face_encoding(reference_image_path: str):
    reference_image = face_recognition.load_image_file(reference_image_path)

    return face_recognition.face_encodings(reference_image)[0]


def smooth_coordinates(coordinates: list, window_size: int = 30):
    left_padding_size = window_size // 2
    right_padding_size = window_size - 1 - left_padding_size

    padded_coordinates = np.pad(
        coordinates, (left_padding_size, right_padding_size), mode="edge"
    )

    averaging_kernel = np.ones(window_size) / window_size

    smoothed_coordinates = np.convolve(
        padded_coordinates, averaging_kernel, mode="valid"
    )

    return smoothed_coordinates


SCENE_CUT_THRESHOLD = 25.0


def auto_reframe_with_face_tracking(
    reference_image_path: str, input_video_path: str, output_video_path: str
):
    temp_video_path = "/tmp/temp_silent_video.mp4"

    try:
        cap = cv.VideoCapture(input_video_path)
        fps = cap.get(cv.CAP_PROP_FPS)
        video_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        target_video_width = int(video_height * (9 / 16))

        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        out = cv.VideoWriter(
            temp_video_path, fourcc, fps, (target_video_width, video_height)
        )

        reference_face_encoding = get_reference_face_encoding(reference_image_path)

        center_x_history = []
        box_history = []

        last_known_x = video_width // 2
        last_known_box = None

        is_locked_on = False
        frame_count = 0

        tracker = None
        previous_gray_frame = None

        print("NOTE: Analyzing face positions...")

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

            if previous_gray_frame is not None:
                frame_difference = cv.absdiff(gray_frame, previous_gray_frame).mean()

                if frame_difference > SCENE_CUT_THRESHOLD:
                    print(
                        f"NOTE: Scene cut detected at frame {frame_count}!!! Resetting tracker..."
                    )
                    tracker = None
                    is_locked_on = False

            previous_gray_frame = gray_frame

            if not is_locked_on:
                print(f"NOTE: Searching for target face on frame {frame_count}...")

                rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

                face_locations = face_recognition.face_locations(img=rgb_frame)
                face_encodings = face_recognition.face_encodings(
                    face_image=rgb_frame, known_face_locations=face_locations
                )

                matched_faces = []

                for (top, right, bottom, left), face_encoding in zip(
                    face_locations, face_encodings
                ):
                    matches = face_recognition.compare_faces(
                        known_face_encodings=[reference_face_encoding],
                        face_encoding_to_check=face_encoding,
                        tolerance=0.60,
                    )

                    if matches[0]:
                        x, y = left, top
                        bounding_box_width = right - left
                        bounding_box_height = bottom - top

                        matched_faces.append(
                            (x, y, bounding_box_width, bounding_box_height)
                        )

                if len(matched_faces) == 1:
                    x, y, bounding_box_width, bounding_box_height = matched_faces[0]

                    tracker = cv.TrackerCSRT.create()
                    tracker.init(frame, (x, y, bounding_box_width, bounding_box_height))

                    is_locked_on = True
                    last_known_x = x + (bounding_box_width // 2)
                    last_known_box = (top, right, bottom, left)

                    print(f"NOTE: Locked onto face at frame {frame_count}")

                elif len(matched_faces) > 1:
                    print(
                        f"WARNING: Skipping frame {frame_count}. Found {len(matched_faces)} ambiguous face matches"
                    )
                    last_known_box = None

            else:
                success, bounding_box = tracker.update(frame)

                if success:
                    x, y, bounding_box_width, bounding_box_height = map(
                        int, bounding_box
                    )

                    last_known_x = x + (bounding_box_width // 2)
                    last_known_box = (
                        y,
                        x + bounding_box_width,
                        y + bounding_box_height,
                        x,
                    )
                else:
                    print(
                        f"WARNING: Face tracking lost on frame {frame_count}. Falling back..."
                    )
                    last_known_box = None
                    is_locked_on = False

            center_x_history.append(last_known_x)
            box_history.append(last_known_box)
        cap.release()

        print("NOTE: Generating cropped video based on identified face positions...")

        cap = cv.VideoCapture(input_video_path)

        smoothed_center_x_history = smooth_coordinates(center_x_history, window_size=30)

        frame_index = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            center_x = int(smoothed_center_x_history[frame_index])

            start_x = max(0, center_x - (target_video_width // 2))
            end_x = start_x + target_video_width

            if end_x > video_width:
                end_x = video_width
                start_x = video_width - target_video_width

            cropped_frame = frame[:, start_x:end_x]

            current_box = box_history[frame_index]
            if current_box is not None:
                top, right, bottom, left = current_box

                box_left_adjusted = left - start_x
                box_right_adjusted = right - start_x

                cv.rectangle(
                    cropped_frame,
                    (box_left_adjusted, top),
                    (box_right_adjusted, bottom),
                    (0, 255, 0),
                    3,
                )

            out.write(cropped_frame)

            frame_index += 1

        cap.release()
        out.release()

        print("NOTE: Merging audio with FFmpeg...")

        command = [
            "ffmpeg",
            "-hide_banner",  # Hide ffmpeg startup banner
            "-loglevel",
            "error",  # Hide all logs except for errors
            "-y",  # Overwrite output file if it already exists
            "-i",
            input_video_path,
            "-i",
            temp_video_path,
            "-c:v",
            "libx264",  # Encode video with H.264 codec
            "-c:a",
            "aac",  # Encode audio to AAC for compatibility
            "-b:a",
            "192k",  # Specify audio bitrate of 192 kbps
            "-ar",
            "48000",  # Specify audio sample rate of 48 kHz
            "-preset",
            "medium",  # Specify medium encoding speed
            "-crf",
            "22",  # Specify high video quality
            "-map",
            "1:v:0",  # Use video from temp video path
            "-map",
            "0:a:0",  # Use audio from input video path
            output_video_path,
        ]

        subprocess.run(command, capture_output=True, text=True, check=True)

        print(
            f"NOTE: Successfully finished auto_reframe_with_face_recognition and saved output to {output_video_path}"
        )

    except Exception as e:
        print(f"ERROR: Failed in auto_reframe_with_face_recognition: {e}")

    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
            print(f"NOTE: Successfully deleted video from {temp_video_path}")


if __name__ == "__main__":
    person = "Benjamin_Jake_Cox"

    reference_image_path = (
        f"/Users/yuchengu/Desktop/AutoReframe/videos/{person}_reference_face.png"
    )

    input_video_path = f"/Users/yuchengu/Desktop/AutoReframe/videos/{person}.mp4"

    output_video_path = (
        f"/Users/yuchengu/Desktop/AutoReframe/videos/{person}_portrait_bounding_box.mp4"
    )

    auto_reframe_with_face_tracking(
        reference_image_path, input_video_path, output_video_path
    )
