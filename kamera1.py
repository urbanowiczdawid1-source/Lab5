import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3
)

with HandLandmarker.create_from_options(options) as landmarker:

    print("Wczytywanie zdjęcia...")

    image = mp.Image.create_from_file("zdjecie.jpg")

    print("Rozmiar:", image.width, "x", image.height)

    result = landmarker.detect(image)

    print("Wynik detekcji:")
    print(result)

    if result.hand_landmarks:

        print("\nWykryto dłoń!")

        hand = result.hand_landmarks[0]

        for i, landmark in enumerate(hand):
            print(
                f"{i:2d}: "
                f"x={landmark.x:.4f}, "
                f"y={landmark.y:.4f}, "
                f"z={landmark.z:.4f}"
            )

    else:
        print("Nie wykryto dłoni.")