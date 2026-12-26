import pandas as pd

import rag

# (question in your own words, expected focus_area; None = out of scope)
TESTS = [
    ("How can doctors tell if someone has glaucoma?", "Glaucoma"),
    ("Why do people get high blood pressure?", "High Blood Pressure"),
    ("What are the warning signs of a stroke?", "Stroke"),
    ("How is breast cancer treated?", "Breast Cancer"),
    ("Who is more likely to develop prostate cancer?", "Prostate Cancer"),
    ("What can I do to lower my cholesterol?", "High Blood Cholesterol"),
    ("How do I protect myself from skin cancer?", "Skin Cancer"),
    ("What happens to memory in Alzheimer's?", "Alzheimer's Disease"),
    ("What is the best laptop for programming?", None),
    ("Who won the last World Cup?", None),
]

rows = []
for question, expected in TESTS:
    hits = rag.retrieve(question, top_k=5)
    rank = next((i for i, h in enumerate(hits, 1)
                 if expected and h["focus_area"].lower() == expected.lower()), 0)
    rows.append({"question": question, "expected": expected, "rank": rank,
                 "best_distance": hits[0]["distance"]})

df = pd.DataFrame(rows)
inside, outside = df[df.expected.notna()], df[df.expected.isna()]
print(df.to_string(index=False))
print(f"Hit@5: {(inside['rank'] > 0).mean():.2f}")
print(f"MRR@5: {inside['rank'].map(lambda r: 1 / r if r else 0).mean():.2f}")
print(f"Max in-scope distance: {inside.best_distance.max():.2f}")
print(f"Min out-of-scope distance: {outside.best_distance.min():.2f}")
