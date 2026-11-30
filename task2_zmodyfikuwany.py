import time
from collections import Counter
from datetime import datetime

import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------------------------------------------------
# 1. Konfiguracja detektora obiektów
# ---------------------------------------------------------

MODEL_PATH = "efficientdet_lite0.tflite"

TOP_K = 3              # Liczba wyników wypisywanych w konsoli
PRINT_INTERVAL = 1.0   # Co ile sekund wypisywać wynik w konsoli

# Po ilu sekundach nieobecności obiekt uznajemy za zniknięty
# (chroni przed "migotaniem", gdy detektor zgubi obiekt na 1-2 klatki)
DISAPPEAR_TIMEOUT = 1.0

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.ObjectDetectorOptions(
    base_options=base_options,
    score_threshold=0.45,   # Minimalna pewność detekcji
    max_results=10          # Maksymalna liczba obiektów (limit zliczania)
)

detector = vision.ObjectDetector.create_from_options(options)


# ---------------------------------------------------------
# Śledzenie czasu pojawienia się obiektów
# ---------------------------------------------------------

# nazwa obiektu -> {"first_seen": godzina pojawienia, "last_seen": time.time()}
active_objects = {}


def update_objects(detections, now):

    names = {
        d.categories[0].category_name
        for d in detections
        if d.categories
    }

    # Nowe obiekty - zapamiętujemy godzinę systemową pojawienia się
    for name in names:
        if name not in active_objects:
            first_seen = datetime.now()
            active_objects[name] = {
                "first_seen": first_seen,
                "last_seen": now
            }
            print(f"[{first_seen:%H:%M:%S}] Pojawil sie obiekt: {name}")
        else:
            active_objects[name]["last_seen"] = now

    # Usuwamy obiekty, których nie widać dłużej niż DISAPPEAR_TIMEOUT
    for name in list(active_objects):
        if now - active_objects[name]["last_seen"] > DISAPPEAR_TIMEOUT:
            del active_objects[name]


def appear_time(name):

    obj = active_objects.get(name)
    return obj["first_seen"].strftime("%H:%M:%S") if obj else "--:--:--"


# ---------------------------------------------------------
# Funkcja wypisująca wynik klasyfikacji w konsoli
# ---------------------------------------------------------

def print_classification(detections, top_k=TOP_K):

    # Najlepsza kategoria z każdej detekcji
    results = [
        (d.categories[0].category_name, d.categories[0].score)
        for d in detections
        if d.categories
    ]

    # Sortowanie malejąco wg pewności i wybór top_k
    results.sort(key=lambda r: r[1], reverse=True)
    results = results[:top_k]

    print("wynik klasyfikacji:")

    if not results:
        print("  brak wykrytych obiektow")
    else:
        for i, (name, score) in enumerate(results, start=1):
            print(
                f"  {i}. {name}: {score * 100:.1f}% "
                f"(pojawil sie o {appear_time(name)})"
            )

    # Zliczanie obiektów każdej klasy osobno
    counts = Counter(
        d.categories[0].category_name
        for d in detections
        if d.categories
    )

    print("zliczone obiekty:")

    if not counts:
        print("  brak")
    else:
        for name, count in counts.most_common():
            print(f"  {name}: {count}")

        print(f"  razem: {sum(counts.values())}")

    print()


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
print("Detekcja obiektow uruchomiona.")
print("Nacisnij 'q' lub Ctrl+C, aby zakonczyc program.")


# ---------------------------------------------------------
# 3. Główna pętla programu
# ---------------------------------------------------------

prev_time = 0
last_print_time = 0

try:

    while True:

        # -------------------------------------------------
        # Pobranie obrazu z Picamera2
        # -------------------------------------------------

        rgb_frame = picam2.capture_array()


        # -------------------------------------------------
        # Konwersja numpy -> MediaPipe Image
        # -------------------------------------------------

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # -------------------------------------------------
        # Detekcja obiektów
        # -------------------------------------------------

        detection_result = detector.detect(mp_image)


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
        # Aktualizacja czasu pojawienia się obiektów
        # -------------------------------------------------

        update_objects(detection_result.detections, curr_time)


        # -------------------------------------------------
        # Wypisanie wyniku klasyfikacji w konsoli
        # -------------------------------------------------

        if curr_time - last_print_time >= PRINT_INTERVAL:
            print_classification(detection_result.detections)
            last_print_time = curr_time


        # -------------------------------------------------
        # Konwersja RGB -> BGR dla OpenCV
        # -------------------------------------------------

        display_frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR
        )


        # -------------------------------------------------
        # Rysowanie wykrytych obiektów
        # -------------------------------------------------

        for detection in detection_result.detections:

            bbox = detection.bounding_box

            start_point = (
                bbox.origin_x,
                bbox.origin_y
            )

            end_point = (
                bbox.origin_x + bbox.width,
                bbox.origin_y + bbox.height
            )


            # -------------------------------------------------
            # Rysowanie prostokąta
            # -------------------------------------------------

            cv2.rectangle(
                display_frame,
                start_point,
                end_point,
                (0, 165, 255),
                2
            )


            # -------------------------------------------------
            # Pobranie najlepszej kategorii
            # -------------------------------------------------

            category = detection.categories[0]

            label = (
                f"{category.category_name} "
                f"({category.score * 100:.0f}%) "
                f"{appear_time(category.category_name)}"
            )


            # -------------------------------------------------
            # Wyświetlenie nazwy obiektu
            # -------------------------------------------------

            text_y = max(
                bbox.origin_y - 10,
                20
            )

            cv2.putText(
                display_frame,
                label,
                (bbox.origin_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2
            )


        # -------------------------------------------------
        # Wyświetlenie FPS i liczby obiektów
        # -------------------------------------------------

        info = (
            f"FPS: {fps:.1f} | "
            f"Obiekty: {len(detection_result.detections)}"
        )

        cv2.putText(
            display_frame,
            info,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


        # -------------------------------------------------
        # Wyświetlenie obrazu
        # -------------------------------------------------

        cv2.imshow(
            "MediaPipe - Object Detector",
            display_frame
        )


        # -------------------------------------------------
        # q = zakończenie programu
        # -------------------------------------------------

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


except KeyboardInterrupt:

    print("\nProgram przerwany przez Ctrl+C.")


finally:

    # -----------------------------------------------------
    # 4. Zatrzymanie kamery
    # -----------------------------------------------------

    picam2.stop()

    detector.close()

    cv2.destroyAllWindows()

    print("Koniec programu.")