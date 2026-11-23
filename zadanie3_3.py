"""
Laboratorium 5 - Zadanie 3.3
Rozpoznawanie gestów dłoni ze zdjęcia (.jpg / .png) przy pomocy MediaPipe Hand Landmarker.

Program sprawdza kolejno:
  1. Czy palec wskazujący jest wyprostowany?
  2. Czy palec środkowy jest wyprostowany?
  3. Gest victory (wskazujący i środkowy wyprostowane, reszta zwinięta)
  4. Gest OK / NIE OK (kciuk w górę / kciuk w dół)

Uruchomienie:
    python Zadanie3_3.py                    -> analizuje photo.jpg
    python Zadanie3_3.py v.jpg ok.png nok.jpg -> analizuje kilka plików po kolei

Numeracja punktów dłoni (21 punktów):
    0 nadgarstek
    1-4   kciuk            (1 CMC, 2 MCP, 3 IP,  4 czubek)
    5-8   wskazujący       (5 MCP, 6 PIP, 7 DIP, 8 czubek)
    9-12  środkowy
    13-16 serdeczny
    17-20 mały palec

Układ współrzędnych (znormalizowany 0..1):
    x rośnie w prawo (0 = lewa krawędź zdjęcia, 1 = prawa)
    y rośnie w DÓŁ   (0 = górna krawędź zdjęcia, 1 = dolna)
    => punkt "wyżej" na zdjęciu ma MNIEJSZE y.
"""

import math
import sys

import mediapipe as mp

# ---------------------------------------------------------
# Indeksy punktów charakterystycznych
# ---------------------------------------------------------
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20


# ---------------------------------------------------------
# Funkcje pomocnicze
# ---------------------------------------------------------
def odleglosc(a, b):
    """Odległość między dwoma punktami w płaszczyźnie obrazu (x, y)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def palec_wyprostowany(hand, tip, pip):
    """
    Palec wyprostowany (do góry) - zgodnie z podpowiedzią z instrukcji:
    czubek palca jest wyżej niż staw PIP, czyli ma mniejsze y.
    Działa, gdy dłoń jest ustawiona pionowo, palcami do góry.
    Dodatkowo palec nie może być zwinięty - inaczej przy dłoni odwróconej
    (np. kciuk w dół) zgięty palec mógłby mieć czubek nad stawem PIP.
    """
    return hand[tip].y < hand[pip].y and not palec_zwiniety(hand, tip, pip)


def palec_zwiniety(hand, tip, pip):
    """
    Palec zwinięty - czubek jest bliżej nadgarstka niż staw PIP.
    Ten test nie zależy od obrotu dłoni, więc działa też przy geście
    kciuka w górę / w dół, gdzie dłoń jest ułożona bokiem.
    """
    return odleglosc(hand[tip], hand[WRIST]) < odleglosc(hand[pip], hand[WRIST])


def kciuk_odchylony(hand):
    """
    Kciuk odchylony od dłoni - czubek kciuka jest dalej od podstawy
    małego palca (17) niż staw IP kciuka. Gdy kciuk jest schowany na
    dłoni, czubek jest bliżej punktu 17 niż staw IP.
    """
    return odleglosc(hand[THUMB_TIP], hand[PINKY_MCP]) > odleglosc(hand[THUMB_IP], hand[PINKY_MCP])


def cztery_palce_zwiniete(hand):
    """Wskazujący, środkowy, serdeczny i mały palec są zwinięte (pięść)."""
    return (palec_zwiniety(hand, INDEX_TIP, INDEX_PIP)
            and palec_zwiniety(hand, MIDDLE_TIP, MIDDLE_PIP)
            and palec_zwiniety(hand, RING_TIP, RING_PIP)
            and palec_zwiniety(hand, PINKY_TIP, PINKY_PIP))


def kierunek_kciuka(hand):
    """
    Zwraca "gora", "dol" albo None.
    Kciuk wskazuje pionowo, gdy różnica y między czubkiem (4) a stawem MCP (2)
    jest większa niż różnica x (kciuk bardziej pionowo niż poziomo).
    """
    dx = hand[THUMB_TIP].x - hand[THUMB_MCP].x
    dy = hand[THUMB_TIP].y - hand[THUMB_MCP].y
    if abs(dy) <= abs(dx):
        return None  # kciuk ułożony poziomo
    if hand[THUMB_TIP].y < hand[THUMB_IP].y < hand[THUMB_MCP].y:
        return "gora"  # y maleje ku czubkowi -> kciuk w górę
    if hand[THUMB_TIP].y > hand[THUMB_IP].y > hand[THUMB_MCP].y:
        return "dol"   # y rośnie ku czubkowi -> kciuk w dół
    return None


# ---------------------------------------------------------
# Analiza gestów dla jednej dłoni
# ---------------------------------------------------------
def analizuj_dlon(hand):
    """Sprawdza kolejno 4 warunki z zadania i wypisuje komentarze. Zwraca nazwę gestu."""
    index_up = palec_wyprostowany(hand, INDEX_TIP, INDEX_PIP)
    middle_up = palec_wyprostowany(hand, MIDDLE_TIP, MIDDLE_PIP)
    ring_up = palec_wyprostowany(hand, RING_TIP, RING_PIP)
    pinky_up = palec_wyprostowany(hand, PINKY_TIP, PINKY_PIP)

    # 1. Palec wskazujący
    print("1. Palec wskazujący wyprostowany? ->", "TAK" if index_up else "NIE")
    if index_up and not middle_up and not ring_up and not pinky_up:
        print("   Komentarz: tylko palec wskazujący jest wyprostowany (gest 'wskazywanie').")

    # 2. Palec środkowy
    print("2. Palec środkowy wyprostowany?   ->", "TAK" if middle_up else "NIE")
    if middle_up and not index_up and not ring_up and not pinky_up:
        print("   Komentarz: tylko palec środkowy jest wyprostowany.")

    # 3. Victory: wskazujący i środkowy w górze, serdeczny, mały i kciuk zwinięte
    victory = (index_up and middle_up
               and palec_zwiniety(hand, RING_TIP, RING_PIP)
               and palec_zwiniety(hand, PINKY_TIP, PINKY_PIP)
               and not kciuk_odchylony(hand))
    print("3. Gest victory?                  ->", "TAK" if victory else "NIE")

    # 4. Kciuk w górę / w dół: kciuk odchylony i pionowy, pozostałe palce w pięści
    kierunek = None
    if kciuk_odchylony(hand) and cztery_palce_zwiniete(hand):
        kierunek = kierunek_kciuka(hand)
    if kierunek == "gora":
        print("4. Gest OK / NIE OK?              -> OK (kciuk w górę)")
    elif kierunek == "dol":
        print("4. Gest OK / NIE OK?              -> NIE OK (kciuk w dół)")
    else:
        print("4. Gest OK / NIE OK?              -> brak (kciuk nie wskazuje w górę ani w dół)")

    # Podsumowanie - komentarz dla rozpoznanego gestu
    if victory:
        gest = "VICTORY"
        print(">>> Rozpoznano gest VICTORY - znak zwycięstwa! ✌")
    elif kierunek == "gora":
        gest = "OK"
        print(">>> Rozpoznano gest OK - kciuk w górę, wszystko w porządku! 👍")
    elif kierunek == "dol":
        gest = "NIE_OK"
        print(">>> Rozpoznano gest NIE OK - kciuk w dół, coś jest nie tak! 👎")
    elif index_up and not middle_up and not ring_up and not pinky_up:
        gest = "WSKAZUJACY"
        print(">>> Rozpoznano wyprostowany palec wskazujący ☝")
    elif middle_up and not index_up and not ring_up and not pinky_up:
        gest = "SRODKOWY"
        print(">>> Rozpoznano wyprostowany palec środkowy")
    else:
        gest = "NIEZNANY"
        print(">>> Nie rozpoznano żadnego z badanych gestów.")
    return gest


# ---------------------------------------------------------
# Konfiguracja MediaPipe (jak w programie kamera1.py)
# ---------------------------------------------------------
def main():
    pliki = sys.argv[1:] or ["zdjecie2.jpg"]

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )

    with HandLandmarker.create_from_options(options) as landmarker:
        for plik in pliki:
            print("=" * 60)
            print("Plik:", plik)
            try:
                image = mp.Image.create_from_file(plik)
            except Exception as e:
                print("Nie udało się wczytać pliku:", e)
                continue
            print("Rozmiar:", image.width, "x", image.height)

            result = landmarker.detect(image)
            if not result.hand_landmarks:
                print("Nie wykryto dłoni.")
                continue

            hand = result.hand_landmarks[0]
            if result.handedness:
                print("Wykryto dłoń:", result.handedness[0][0].category_name)

            # Współrzędne kluczowych punktów (do sprawozdania)
            for i in (WRIST, THUMB_TIP, INDEX_PIP, INDEX_TIP, MIDDLE_PIP, MIDDLE_TIP):
                print(f"   punkt {i:2d}: x={hand[i].x:.4f}, y={hand[i].y:.4f}, z={hand[i].z:.4f}")
            print("-" * 60)

            analizuj_dlon(hand)


if __name__ == "__main__":
    main()