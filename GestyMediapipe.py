import time
import mediapipe as mp
from picamera2 import Picamera2

# ---------------------------------------------------------
# 1. Konfiguracja kamery
# ---------------------------------------------------------
picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (640, 480),
        "format": "RGB888"
    }
)

picam2.configure(config)
picam2.start()
time.sleep(1)

# ---------------------------------------------------------
# 2. Konfiguracja MediaPipe
# ---------------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def print_result(result, output_image, timestamp_ms):

    if result.gestures:

        gesture = result.gestures[0][0]

        print(
            f"Gest: {gesture.category_name}, "
            f"pewnosc: {gesture.score:.2f}"
        )


options = GestureRecognizerOptions(

    base_options=BaseOptions(
        model_asset_path="gesture_recognizer.task"
    ),

    running_mode=VisionRunningMode.LIVE_STREAM,

    num_hands=2,

    result_callback=print_result,
)

# ---------------------------------------------------------
# 3. Uruchomienie Gesture Recognizer
# ---------------------------------------------------------

with GestureRecognizer.create_from_options(options) as recognizer:

    print("Rozpoznawanie gestow uruchomione.")
    print("Ctrl+C aby zakonczyc.")

    try:

        while True:

            # Pobranie klatki z kamery
            rgb_frame = picam2.capture_array()

            # Konwersja numpy -> MediaPipe Image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Timestamp wymagany przez LIVE_STREAM
            timestamp_ms = int(time.monotonic() * 1000)

            # Rozpoznanie gestu
            recognizer.recognize_async(
                mp_image,
                timestamp_ms
            )

    except KeyboardInterrupt:

        print("\nKoniec programu.")

# ---------------------------------------------------------
# 4. Zatrzymanie kamery
# ---------------------------------------------------------

picam2.stop()