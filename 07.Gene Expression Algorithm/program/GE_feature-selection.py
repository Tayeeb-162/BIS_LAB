import os
import numpy as np
import pandas as pd
import random
import time
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)
print("1WN24CS162_MOHAMMED-TAYEEB-BAIG")
from gplearn.genetic import SymbolicRegressor
from gplearn.fitness import make_fitness

RANDOM_STATE = 42

GA_POPULATION = 10
GA_GENERATIONS = 6

CROSSOVER_RATE = 0.70
MUTATION_RATE = 0.05

GP_POPULATION = 40
GP_GENERATIONS = 5

FEATURE_PENALTY = 0.01

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# 1. LOAD DATASET

# 1. LOAD DATASET

from tkinter import Tk, filedialog

print("\nLoading Bank Marketing Dataset...")

root = Tk()
root.withdraw()
root.attributes("-topmost", True)

DATASET_PATH = filedialog.askopenfilename(
    title="Select Bank Marketing Dataset",
    filetypes=[
        ("CSV Files", "*.csv"),
        ("All Files", "*.*")
    ]
)

root.destroy()

if not DATASET_PATH:
    raise FileNotFoundError(
        "No dataset selected!"
    )

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

print("Selected dataset:", DATASET_PATH)

dataset = pd.read_csv(
    DATASET_PATH,
    sep=";"
)

print("Dataset loaded successfully!")
print("Total records:", len(dataset))
print("Total columns:", len(dataset.columns))
# 2. PREPROCESSING

dataset = dataset.drop(columns=["duration"], errors="ignore")

X = dataset.drop(columns=["y"])

y = dataset["y"].map({
    "no": 0,
    "yes": 1
}).to_numpy()

X = pd.get_dummies(X, dtype=int)

feature_names = np.array(X.columns)

X = X.to_numpy(dtype=float)

n_features = X.shape[1]

print("Total features:", n_features)

# 3. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train
)

# 4. SCALING

scaler = StandardScaler()

X_fit = scaler.fit_transform(X_fit)
X_val = scaler.transform(X_val)

# 5. GP FITNESS FUNCTION

def classification_fitness(y_true, y_pred, sample_weight):

    predictions = (y_pred >= 0.5).astype(int)

    recalls = []

    for label in [0, 1]:

        mask = y_true == label

        if np.any(mask):

            correct = (
                predictions[mask] == label
            ).astype(float)

            recalls.append(
                np.average(
                    correct,
                    weights=sample_weight[mask]
                )
            )

    return np.mean(recalls)


accuracy_metric = make_fitness(
    function=classification_fitness,
    greater_is_better=True
)

# 6. CREATE GP MODEL

def create_gp_model(seed=RANDOM_STATE):

    return SymbolicRegressor(
        population_size=GP_POPULATION,
        generations=GP_GENERATIONS,

        function_set=("add", "sub", "mul", "div"),

        metric=accuracy_metric,

        tournament_size=5,
        stopping_criteria=1.0,

        p_crossover=0.50,
        p_subtree_mutation=0.50,

        p_hoist_mutation=0.0,
        p_point_mutation=0.0,

        max_samples=1.0,
        init_depth=(2, 5),

        parsimony_coefficient=0.001,

        random_state=seed,
        verbose=0,
        n_jobs=1
    )
# 7. INITIALIZE POPULATION

def initialize_population():

    population = []

    for _ in range(GA_POPULATION):

        chromosome = np.random.randint(
            0, 2, size=n_features
        )

        if chromosome.sum() == 0:
            chromosome[np.random.randint(n_features)] = 1

        population.append(chromosome)

    return population


# 8. FITNESS EVALUATION

fitness_cache = {}

def evaluate_fitness(chromosome):

    key = tuple(chromosome)

    if key in fitness_cache:
        return fitness_cache[key]

    selected_indices = np.where(chromosome == 1)[0]

    X_selected_train = X_fit[:, selected_indices]
    X_selected_val = X_val[:, selected_indices]

    gp_model = create_gp_model()

    gp_model.fit(X_selected_train, y_fit)

    predictions = gp_model.predict(X_selected_val)

    predictions = (predictions >= 0.5).astype(int)

    score = balanced_accuracy_score(
        y_val, predictions
    )

    feature_ratio = len(selected_indices) / n_features

    fitness = score - FEATURE_PENALTY * feature_ratio

    fitness_cache[key] = fitness

    return fitness


# 9. SELECTION

def selection(population):

    tournament = random.sample(
        population,
        min(5, len(population))
    )

    winner = max(
        tournament,
        key=evaluate_fitness
    )

    return winner.copy()


# 10. CROSSOVER

def crossover(parent1, parent2):

    child1 = parent1.copy()
    child2 = parent2.copy()

    if n_features > 1 and random.random() < CROSSOVER_RATE:

        point = random.randint(1, n_features - 1)

        child1 = np.concatenate((
            parent1[:point],
            parent2[point:]
        ))

        child2 = np.concatenate((
            parent2[:point],
            parent1[point:]
        ))

    return child1, child2


# 11. MUTATION

def mutation(chromosome):

    child = chromosome.copy()

    for i in range(n_features):

        if random.random() < MUTATION_RATE:
            child[i] = 1 - child[i]

    if child.sum() == 0:
        child[np.random.randint(n_features)] = 1

    return child


# 12. GENETIC ALGORITHM

def genetic_algorithm():

    population = initialize_population()

    best_chromosome = None
    best_fitness = -np.inf

    fitness_history = []

    print("\nStarting Genetic Algorithm...")

    for generation in range(GA_GENERATIONS):

        scores = [
            evaluate_fitness(individual)
            for individual in population
        ]

        generation_best = np.argmax(scores)

        if scores[generation_best] > best_fitness:

            best_fitness = scores[generation_best]

            best_chromosome = population[
                generation_best
            ].copy()

        fitness_history.append(best_fitness)

        print(
            f"Generation {generation + 1}/{GA_GENERATIONS} "
            f"| Fitness: {best_fitness:.4f} "
            f"| Features: {best_chromosome.sum()}"
        )

        new_population = [
            best_chromosome.copy()
        ]

        while len(new_population) < GA_POPULATION:

            parent1 = selection(population)
            parent2 = selection(population)

            child1, child2 = crossover(parent1, parent2)

            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < GA_POPULATION:
                new_population.append(child2)

        population = new_population

    return best_chromosome, fitness_history


# 13. RUN FEATURE SELECTION

print("\n===== SLUG FEATURE SELECTION =====")

start_time = time.time()

best_features, history = genetic_algorithm()

execution_time = time.time() - start_time

selected_indices = np.where(best_features == 1)[0]

selected_features = feature_names[selected_indices]

print("\nSELECTED BANKING FEATURES:")

for feature in selected_features:
    print("-", feature)

print("Original features:", n_features)
print("Selected features:", len(selected_indices))

print(
    "Feature reduction:",
    round(
        (1 - len(selected_indices) / n_features) * 100,
        2
    ),
    "%"
)

print("Execution time:", round(execution_time, 2))
# 14. FINAL DATA PREPROCESSING

final_scaler = StandardScaler()

X_train_processed = final_scaler.fit_transform(X_train)
X_test_processed = final_scaler.transform(X_test)

X_train_selected = X_train_processed[:, selected_indices]
X_test_selected = X_test_processed[:, selected_indices]


# 15. GP WITH FEATURE SELECTION

print("\nTraining GP with selected features...")

final_gp = create_gp_model(seed=RANDOM_STATE + 1)

final_gp.fit(X_train_selected, y_train)

gp_predictions = (
    final_gp.predict(X_test_selected) >= 0.5
).astype(int)


# 16. RANDOM FOREST

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1
)

rf.fit(X_train_processed, y_train)

rf_predictions = rf.predict(X_test_processed)


# 17. GP WITHOUT FEATURE SELECTION

print("\nTraining GP without feature selection...")

baseline_gp = create_gp_model(seed=RANDOM_STATE + 1)

baseline_gp.fit(X_train_processed, y_train)

baseline_predictions = (
    baseline_gp.predict(X_test_processed) >= 0.5
).astype(int)


# 18. MODEL EVALUATION

def evaluate_model(name, y_true, predictions):

    accuracy = accuracy_score(y_true, predictions)

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    balanced = balanced_accuracy_score(
        y_true, predictions
    )

    print("\n==============================")
    print(name)
    print("==============================")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        predictions,
        target_names=[
            "No Subscription",
            "Subscription"
        ],
        zero_division=0
    ))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Balanced Accuracy": balanced
    }


slug_results = evaluate_model(
    "GA + GP (SLUG-inspired)",
    y_test,
    gp_predictions
)

gp_results = evaluate_model(
    "GP Without Feature Selection",
    y_test,
    baseline_predictions
)

rf_results = evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)


# 19. MODEL COMPARISON

results = [
    slug_results,
    gp_results,
    rf_results
]

print("\n========== MODEL COMPARISON ==========")

for result in results:

    print(
        result["Model"],
        "| Accuracy:",
        round(result["Accuracy"] * 100, 2),
        "%",
        "| F1:",
        round(result["F1 Score"], 4)
    )
# 20. FITNESS CONVERGENCE GRAPH

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, GA_GENERATIONS + 1),
    history,
    marker="o",
    color="green"
)

plt.title("GA Fitness Convergence")

plt.xlabel("Generation")
plt.ylabel("Best Fitness")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "slug_fitness_convergence.png")
)

plt.show()


# 21. SELECTED FEATURES GRAPH

plt.figure(figsize=(11, 8))

plt.barh(
    selected_features,
    np.ones(len(selected_features)),
    color="teal"
)

plt.title("Banking Factors Selected by GA")

plt.xlabel("Selection Status")
plt.ylabel("Banking Features")

plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "slug_selected_features.png")
)

plt.show()


# 22. MODEL ACCURACY COMPARISON

model_names = [r["Model"] for r in results]

accuracies = [
    r["Accuracy"] * 100 for r in results
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    model_names,
    accuracies,
    color=["green", "orange", "steelblue"]
)

plt.ylabel("Accuracy (%)")
plt.title("Bank Marketing Model Comparison")

plt.ylim(0, 100)

plt.xticks(rotation=15, ha="right")

for bar in bars:

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{bar.get_height():.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "slug_model_comparison.png")
)

plt.show()


# 23. CONFUSION MATRIX

cm = confusion_matrix(y_test, gp_predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Subscription",
        "Subscription"
    ]
)

display.plot(cmap="Blues")

plt.title("GA + GP Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "slug_confusion_matrix.png")
)

plt.show()


# 24. FINAL GP EXPRESSION

print("\n========== FINAL GP EXPRESSION ==========")

print(final_gp._program)


# 25. SAVE SELECTED FEATURES

pd.DataFrame({
    "Selected Feature": selected_features
}).to_csv(
    os.path.join(
        BASE_DIR,
        "slug_selected_banking_features.csv"
    ),
    index=False
)


# 26. SAVE MODEL RESULTS

pd.DataFrame(results).to_csv(
    os.path.join(
        BASE_DIR,
        "slug_bank_model_comparison.csv"
    ),
    index=False
)


# 27. SAVE FITNESS HISTORY

pd.DataFrame({
    "Generation": range(1, GA_GENERATIONS + 1),
    "Best Fitness": history
}).to_csv(
    os.path.join(
        BASE_DIR,
        "slug_fitness_history.csv"
    ),
    index=False
)


# 28. FINAL SUMMARY

print("\n================================")
print("       PROJECT COMPLETED")
print("================================")

print("Dataset: Bank Marketing Dataset")
print("Algorithm: GA + GP")

print("Original features:", n_features)
print("Selected features:", len(selected_indices))

print(
    "Feature reduction:",
    round(
        (1 - len(selected_indices) / n_features) * 100,
        2
    ),
    "%"
)

print("Best fitness:", round(max(history), 4))

print(
    "Final test accuracy:",
    round(slug_results["Accuracy"] * 100, 2),
    "%"
)

print(
    "Final test F1:",
    round(slug_results["F1 Score"], 4)
)

print("Execution time:", round(execution_time, 2), "seconds")

print("\nSLUG BANKING FEATURE SELECTION COMPLETED!")