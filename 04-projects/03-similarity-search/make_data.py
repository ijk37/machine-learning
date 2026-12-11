#!/usr/bin/env python3
"""
make_data.py: generate the three datasets for the similarity search project.

Everything is invented (seed 37):

  tracks.csv    42 music tracks described by five audio-style numbers
                (tempo, energy, danceability, acousticness, duration) and a genre
  baskets.csv   36 shopping baskets over a 40-product catalog (asymmetric binary)
  reviews.txt   18 short product reviews, one per line, for text similarity

Run:  python make_data.py
"""
import csv
import random

SEED = 37

GENRES = {   # tempo bpm, energy, danceability, acousticness, duration s
    "Ambient": (78, 0.25, 0.30, 0.80, 330),
    "Folk": (98, 0.38, 0.45, 0.82, 215),
    "Pop": (118, 0.68, 0.74, 0.18, 205),
    "Dance": (126, 0.86, 0.84, 0.05, 245),
    "Rock": (138, 0.82, 0.48, 0.10, 250),
    "Hip-hop": (92, 0.66, 0.80, 0.14, 225),
}
SPREAD = (12, 0.09, 0.09, 0.09, 45)
ADJ = ["Neon", "Quiet", "Golden", "Paper", "Velvet", "Hollow", "Silver", "Electric",
       "Distant", "Crimson", "Winter", "Broken", "Midnight", "Wild", "Glass", "Lucky"]
NOUN = ["Harbor", "Engines", "Lanterns", "Rivers", "Signals", "Gardens", "Orbit",
        "Avenue", "Echoes", "Tides", "Static", "Postcards", "Horizon", "Thunder"]

CATALOG = {
    "baker": ["flour", "sugar", "eggs", "butter", "yeast", "vanilla", "baking soda", "cocoa"],
    "breakfast": ["coffee", "milk", "cereal", "bread", "jam", "orange juice", "bananas", "honey"],
    "barbecue": ["charcoal", "sausages", "burger buns", "ketchup", "mustard", "corn", "steak", "lemonade"],
    "health": ["kale", "tofu", "quinoa", "almond milk", "lentils", "spinach", "chia seeds", "hummus"],
    "household": ["detergent", "paper towels", "dish soap", "sponges", "trash bags", "light bulbs",
                  "batteries", "foil"],
}

REVIEWS = [
    "battery life is great and the battery charges fast",
    "the battery drains quickly and battery life is poor",
    "screen is bright and sharp with great colors",
    "the screen cracked after a week and the screen flickers",
    "delivery was fast and the package arrived early",
    "delivery took three weeks and the package was damaged",
    "customer service was helpful and replaced my charger",
    "customer service never answered my emails about the refund",
    "great phone with a sharp screen and long battery life",
    "the camera takes sharp photos even at night",
    "photos look blurry and the camera app crashes",
    "charger stopped working and the battery will not charge",
    "fast delivery and great customer service",
    "the speaker is loud and clear for music and calls",
    "calls drop often and the speaker crackles",
    "battery",
    "screen screen screen bright bright sharp",
    "battery life is great and the battery charges fast battery life is great and the battery charges fast",
]


def main():
    rng = random.Random(SEED)
    titles = rng.sample([f"{a} {n}" for a in ADJ for n in NOUN], 42)
    rows, i = [], 0
    for genre, centre in GENRES.items():
        for _ in range(7):
            vals = [rng.gauss(c, s) for c, s in zip(centre, SPREAD)]
            rows.append({
                "track_id": f"T{i + 1:02d}", "title": titles[i], "genre": genre,
                "tempo_bpm": round(min(max(vals[0], 55), 185)),
                "energy": round(min(max(vals[1], 0.02), 0.99), 2),
                "danceability": round(min(max(vals[2], 0.02), 0.99), 2),
                "acousticness": round(min(max(vals[3], 0.01), 0.99), 2),
                "duration_s": round(min(max(vals[4], 95), 520)),
            })
            i += 1
    order = list(range(len(rows)))
    rng.shuffle(order)
    rows = [rows[k] for k in order]
    for k, r in enumerate(rows):                   # renumber after shuffling
        r["track_id"] = f"T{k + 1:02d}"
    with open("tracks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    products = [p for items in CATALOG.values() for p in items]
    baskets = []
    kinds = list(CATALOG)
    for c in range(1, 37):
        if c % 6 == 0:                             # light shoppers: one or two items
            items = set(rng.sample(products, rng.randint(1, 2)))
            kind = "light"
        else:
            kind = kinds[(c - 1) % len(kinds)]
            own = CATALOG[kind]
            items = set(rng.sample(own, rng.randint(4, 7)))
            items |= set(rng.sample(products, rng.randint(1, 3)))
        baskets.append({"customer": f"C{c:02d}", "shopper_type": kind,
                        "items": ";".join(sorted(items))})
    with open("baskets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["customer", "shopper_type", "items"])
        w.writeheader()
        w.writerows(baskets)

    with open("reviews.txt", "w", encoding="utf-8") as f:
        for k, text in enumerate(REVIEWS, 1):
            f.write(f"R{k:02d}\t{text}\n")
    print(f"wrote tracks.csv ({len(rows)} tracks), baskets.csv ({len(baskets)} baskets, "
          f"{len(products)} products), reviews.txt ({len(REVIEWS)} reviews)")


if __name__ == "__main__":
    main()
