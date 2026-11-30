import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------------------------------------------------
# 1. Konfiguracja modelu klasyfikatora
# ---------------------------------------------------------

MODEL_PATH = "efficientnet_lite0.tflite"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.ImageClassifierOptions(
    base_options=base_options,
    max_results=3,          # 3 najbardziej prawdopodobne klasy
    score_threshold=0.2     # Minimalny próg pewności 20%
)

classifier = vision.ImageClassifier.create_from_options(options)


# ---------------------------------------------------------
# 2. Konfiguracja kamery Picamera2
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

# Czekamy chwilę na uruchomienie kamery
time.sleep(1)

print("Kamera uruchomiona.")
print("Nacisnij 'q', aby zakonczyc program.")


# ---------------------------------------------------------
# 3. Główna pętla programu
# ---------------------------------------------------------

prev_time = 0

try:

    while True:

        # -------------------------------------------------
        # Pobranie klatki z Picamera2
        # -------------------------------------------------

        rgb_frame = picam2.capture_array()


        # -------------------------------------------------
        # Konwersja obrazu do MediaPipe Image
        # -------------------------------------------------

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # -------------------------------------------------
        # Klasyfikacja obrazu
        # -------------------------------------------------

        classification_result = classifier.classify(mp_image)


        # -------------------------------------------------
        # Obliczanie FPS
        # -------------------------------------------------

        curr_time = time.time()

        fps = (
            1 / (curr_time - prev_time)
            if prev_time > 0
            else 0
        )

        prev_time = curr_time


        # -------------------------------------------------
        # Przygotowanie obrazu do OpenCV
        # -------------------------------------------------

        # Picamera2 daje nam RGB888.
        # OpenCV oczekuje obrazu BGR.
        display_frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR
        )


        # -------------------------------------------------
        # Wyświetlenie FPS
        # -------------------------------------------------

        cv2.putText(
            display_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


        # -------------------------------------------------
        # Wyświetlenie wyników klasyfikacji
        # -------------------------------------------------

        if classification_result.classifications:

            categories = (
                classification_result
                .classifications[0]
                .categories
            )

            for idx, category in enumerate(categories):

                label = (
                    f"{category.category_name}: "
                    f"{category.score:.2f}"
                )

                cv2.putText(
                    display_frame,
                    label,
                    (10, 70 + idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )


        # -------------------------------------------------
        # Wyświetlenie obrazu
        # -------------------------------------------------

        cv2.imshow(
            "MediaPipe - Image Classifier",
            display_frame
        )


        # q = zakończenie programu
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


except KeyboardInterrupt:

    print("\nProgram przerwany przez Ctrl+C.")


finally:

    # -----------------------------------------------------
    # 4. Zatrzymanie kamery i zamknięcie okien
    # -----------------------------------------------------

    picam2.stop()
    classifier.close()

    cv2.destroyAllWindows()

    print("Koniec programu.")