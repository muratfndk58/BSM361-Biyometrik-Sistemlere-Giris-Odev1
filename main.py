import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

data = np.load("Features.npz")
Features = data["Features"]

print("Orijinal shape:", Features.shape)

Features = Features[:, :100, :]

print("Yeni shape:", Features.shape)

# Normalize features to [0,1]

min_val = Features.min()
max_val = Features.max()

Features = (Features - min_val) / (max_val - min_val)

print("Min value:", Features.min())
print("Max value:", Features.max())

# Score calculation function

def calculate_score(v1, v2):
    distance = np.linalg.norm(v1 - v2)
    score = 1 / (1 + distance)
    return score


# Genuine scores

genuine_scores = []

for person in range(100):

    vectors = Features[:, person, :]

    for i, j in combinations(range(10), 2):

        v1 = vectors[i]
        v2 = vectors[j]

        s = calculate_score(v1, v2)

        genuine_scores.append(s)

genuine_scores = np.array(genuine_scores)

print("Genuine score sayısı:", len(genuine_scores))


# Imposter scores

imposter_scores = []

for session in range(10):

    for p1, p2 in combinations(range(100), 2):

        v1 = Features[session, p1]
        v2 = Features[session, p2]

        s = calculate_score(v1, v2)

        imposter_scores.append(s)

imposter_scores = np.array(imposter_scores)

print("Imposter score sayısı:", len(imposter_scores))



# Genuine vs Imposter distribution

plt.figure(figsize=(8,5))

plt.hist(genuine_scores, bins=50, alpha=0.6, label="Genuine")
plt.hist(imposter_scores, bins=50, alpha=0.6, label="Imposter")

plt.xlabel("Score")
plt.ylabel("Frequency")
plt.title("Genuine vs Imposter Score Distribution")

plt.legend()

plt.show()

# FAR and FRR calculation

thresholds = np.linspace(0, 1, 200)

FAR = []
FRR = []

for t in thresholds:

    far = np.sum(imposter_scores >= t) / len(imposter_scores)

    frr = np.sum(genuine_scores < t) / len(genuine_scores)

    FAR.append(far)
    FRR.append(frr)

FAR = np.array(FAR)
FRR = np.array(FRR)

# EER calculation

diff = np.abs(FAR - FRR)

idx = np.argmin(diff)

EER = FAR[idx]

eer_threshold = thresholds[idx]

print("EER:", EER)


# FAR-FRR graph

plt.figure(figsize=(8,5))

plt.plot(thresholds, FAR, label="FAR")
plt.plot(thresholds, FRR, label="FRR")

plt.axvline(eer_threshold, color='red', linestyle='--', label="EER Threshold")

plt.xlabel("Threshold")
plt.ylabel("Error Rate")
plt.title("FAR and FRR vs Threshold")

plt.legend()

plt.show()

# FAR vs FRR Curve

plt.figure(figsize=(6,6))

plt.plot(FAR, FRR)

plt.xlabel("FAR")
plt.ylabel("FRR")
plt.title("FAR vs FRR Curve")

plt.show()