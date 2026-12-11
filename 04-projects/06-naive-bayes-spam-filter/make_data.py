#!/usr/bin/env python3
"""
make_data.py: generate messages.csv, synthetic short text messages labeled spam or ham.

Every message is invented from templates and word lists (seed 37). There are
deliberate hard cases on both sides:

  * scams written like a friend's text ("hi mum my phone broke, this is my
    new number") and spam that imitates ordinary messages
  * genuine notifications that sound like spam ("your order has shipped",
    "reply yes to confirm your appointment") and friends who use spammy words
    ("are you free tonight", "I won the office quiz")
  * typos, dropped words and fillers ("pls", "lol", "u") in both classes

Run:  python make_data.py
"""
import csv
import random

SEED = 37
N_SPAM, N_HAM = 220, 380

SLOTS = {
    "prize": ["cash prize", "free cruise", "gift card", "new phone", "holiday voucher", "bonus"],
    "amount": ["$500", "$1000", "$250", "$2000", "$750"],
    "urgency": ["urgent", "final notice", "last chance", "act now", "important"],
    "offer": ["loan", "credit card", "insurance deal", "investment plan", "discount"],
    "day": ["monday", "tuesday", "wednesday", "thursday", "friday", "tomorrow", "tonight"],
    "place": ["the cafe", "the library", "home", "the office", "the gym", "the station"],
    "thing": ["report", "slides", "notes", "keys", "charger", "tickets", "book"],
    "food": ["lunch", "dinner", "pizza", "coffee", "breakfast"],
    "person": ["mum", "dad", "sam", "alex", "jo", "the kids", "your sister"],
}

SPAM = [
    "congratulations you have won a {prize} claim it now by calling this number",
    "{urgency} your account has been suspended click the link to verify your details",
    "you have been selected for a {prize} reply yes to claim before midnight",
    "get a {offer} today with no credit check and guaranteed approval",
    "winner your number was drawn for {amount} text win to claim your prize",
    "{urgency} claim your {amount} refund now click here",
    "exclusive {offer} for you limited time offer reply now",
    "free entry to win a {prize} text free now",
    "your parcel could not be delivered click here to pay the fee",
    "earn {amount} a week working from home no experience needed click now",
    "hi here is the invoice you asked for click to view the document",
    "hey it's me i changed my number please reply on this one",
    "hi mum my phone broke this is my new number can you text me",
    "hi dad i lost my phone can you send money to this account today",
    "is this still your number i have a {thing} for you",
    "we tried to call you about your {thing} please call back today",
    "your {offer} application is approved reply yes to accept",
    "cheap {offer} rates guaranteed call now for a free quote",
    "you won {amount} cash claim your prize today",
]

HAM = [
    "can we move the meeting to {day}",
    "running late see you at {place} in ten minutes",
    "did you remember to bring the {thing}",
    "are you free for {food} {day}",
    "thanks for the {thing} see you {day}",
    "i left my {thing} at {place} can you check",
    "{person} says hi and wants to know about {day}",
    "want to grab {food} after class",
    "call me when you get home",
    "i won the office quiz and got a free {food}",
    "please send me the {thing} before the meeting",
    "happy birthday hope you have a great day",
    "the train is delayed i will be at {place} soon",
    "can you pick up {person} from {place} {day}",
    "good luck with the exam {day}",
    "i will call you back after the meeting",
    "do we need anything for {food} tonight",
    "i put the {thing} on the kitchen table",
    "your order has shipped and will arrive {day}",
    "your appointment is confirmed for {day} reply yes to confirm",
    "the gym has a free class {day} want to come",
    "call me now i am at {place}",
    "can you send me your new number",
    "my phone died call {person} if you need me",
    "your table at the restaurant is booked for {day}",
    "text me when you are free",
    "we won the match {day} drinks at {place}",
]

FILLERS = ["pls", "lol", "u", "ok", "thx", "hi", "so", "just", "btw", "haha"]


def roughen(text, rng):
    """Drop a few words and sprinkle fillers, as people do when texting."""
    words = [w for w in text.split() if rng.random() > 0.08]
    for _ in range(rng.choice([0, 0, 1, 2])):
        words.insert(rng.randrange(len(words) + 1), rng.choice(FILLERS))
    return " ".join(words)


def fill(template, rng):
    out = template
    for slot, words in SLOTS.items():
        while "{" + slot + "}" in out:
            out = out.replace("{" + slot + "}", rng.choice(words), 1)
    return out


def main():
    rng = random.Random(SEED)
    rows = [{"label": "spam", "text": roughen(fill(rng.choice(SPAM), rng), rng)} for _ in range(N_SPAM)]
    rows += [{"label": "ham", "text": roughen(fill(rng.choice(HAM), rng), rng)} for _ in range(N_HAM)]
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = f"M{i:03d}"
    with open("messages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label", "text"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote messages.csv: {len(rows)} messages ({N_SPAM} spam, {N_HAM} ham)")


if __name__ == "__main__":
    main()
