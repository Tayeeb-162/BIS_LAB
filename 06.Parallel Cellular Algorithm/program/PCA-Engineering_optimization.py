
import numpy as np
import matplotlib.pyplot as plt
import csv
from concurrent.futures import ThreadPoolExecutor
print("1WN24CS162_MOHAMMED-TAYEEB-BAIG")
# ============================================================
# 1. ENGINEERING OPTIMIZATION PROBLEMS
# ============================================================

def four_bar_truss(x):

    z1, z2, z3, z4 = x

    f1 = 200 * (
        2*z1 + np.sqrt(2*z2) + np.sqrt(z3) + z4
    )

    f2 = 0.01 * (
        2/z1 + 2*np.sqrt(2)/z2
        - 2*np.sqrt(2)/z3 + 2/z4
    )

    return np.array([f1, f2]), 0.0


def disk_brake(x):

    z1, z2, z3, z4 = x

    area = z2**2 - z1**2
    cubic = z2**3 - z1**3

    if area <= 0 or cubic <= 0:
        return np.array([1e20, 1e20]), 1e20

    f1 = 4.9e-5 * area * (z4 - 1)

    f2 = 9.82e6 * area / (
        cubic * z4 * z3
    )

    g = np.array([
        z2 - z1 - 20,
        30 - 2.5*(z4 - 1),
        0.4 - z3/(3.14*area),
        1 - 2.22e-3*z3*cubic/(area**2),
        2.66e-2*z3*z4*cubic/area - 900
    ])

    violation = float(
        np.sum(np.maximum(g, 0))
    )

    return np.array([f1, f2]), violation


# ============================================================
# 2. PROBLEM PARAMETERS
# ============================================================

PROBLEMS = {

    "truss": {
        "function": four_bar_truss,
        "lower": np.array([1, 1.4142, 1.4142, 1]),
        "upper": np.array([3, 3, 3, 3])
    },

    "brake": {
        "function": disk_brake,
        "lower": np.array([55, 75, 1000, 2]),
        "upper": np.array([80, 110, 3000, 20])
    }
}


# ============================================================
# 3. FITNESS EVALUATION
# ============================================================

def evaluate(x, objective):

    objectives, violation = objective(x)

    objectives = np.asarray(
        objectives, dtype=float
    )

    violation = float(
        np.asarray(violation).sum()
    )

    return objectives, violation


# ============================================================
# 4. PARETO DOMINANCE
# ============================================================

def dominates(a, b):

    fa, ca = a[1]
    fb, cb = b[1]

    ca = float(ca)
    cb = float(cb)

    if ca < cb - 1e-10:
        return True

    if ca > cb + 1e-10:
        return False

    return (
        np.all(fa <= fb) and
        np.any(fa < fb)
    )


# ============================================================
# 5. NON-DOMINATED SOLUTIONS
# ============================================================

def nondominated(population):

    result = []

    for i, individual in enumerate(population):

        dominated_flag = False

        for j, other in enumerate(population):

            if i != j and dominates(other, individual):

                dominated_flag = True
                break

        if not dominated_flag:
            result.append(individual)

    return result


# ============================================================
# 6. HYPERCUBE ARCHIVE MANAGEMENT
# ============================================================

def update_archive(
    archive,
    new_solutions,
    capacity=50,
    divisions=10,
    rng=None
):

    if rng is None:
        rng = np.random.default_rng()

    combined = archive + new_solutions

    archive = nondominated(combined)

    while len(archive) > capacity:

        F = np.array([
            p[1][0] for p in archive
        ])

        fmin = F.min(axis=0)
        fmax = F.max(axis=0)

        span = np.maximum(
            fmax - fmin, 1e-12
        )

        indices = np.floor(
            divisions * (F - fmin) / span
        ).astype(int)

        indices = np.clip(
            indices, 0, divisions - 1
        )

        _, inverse, counts = np.unique(
            indices,
            axis=0,
            return_inverse=True,
            return_counts=True
        )

        crowded_box = np.argmax(counts)

        members = np.where(
            inverse == crowded_box
        )[0]

        remove_index = rng.choice(members)

        archive.pop(int(remove_index))

    return archive


# ============================================================
# 7. MAJORITY RULE
# ============================================================

def majority_rule(
    x, neighbors, lower, upper, rng
):

    center = np.median(
        neighbors, axis=0
    )

    weight = rng.uniform(0, 0.5)

    candidate = x + weight * (center - x)

    return np.clip(
        candidate, lower, upper
    )


# ============================================================
# 8. MINORITY RULE
# ============================================================

def minority_rule(
    x, neighbors, lower, upper, rng
):

    combined = np.vstack([
        x, neighbors
    ])

    rounded = np.round(combined, 4)

    guide = np.zeros_like(x)

    for j in range(len(x)):

        values, counts = np.unique(
            rounded[:, j],
            return_counts=True
        )

        rare_values = values[
            counts == counts.min()
        ]

        guide[j] = rng.choice(rare_values)

    weight = rng.uniform(0, 0.5)

    candidate = x + weight * (guide - x)

    return np.clip(
        candidate, lower, upper
    )


# ============================================================
# 9. MUTATION RULE
# ============================================================

def mutation_rule(
    x, lower, upper, rng
):

    noise = rng.normal(
        0, 0.05, size=len(x)
    ) * (upper - lower)

    return np.clip(
        x + noise, lower, upper
    )


# ============================================================
# 10. CELL EVOLUTION
# ============================================================

def evolve_cell(
    i,
    population,
    fitness,
    lower,
    upper,
    objective,
    archive,
    seed
):

    rng = np.random.default_rng(seed)

    N = len(population)

    # Ring neighborhood
    neighbor_ids = [
        (i - 1) % N,
        (i + 1) % N
    ]

    neighbors = population[neighbor_ids]

    x = population[i]

    candidates = []

    # Majority update
    candidates.append(
        majority_rule(
            x, neighbors, lower, upper, rng
        )
    )

    # Minority update
    candidates.append(
        minority_rule(
            x, neighbors, lower, upper, rng
        )
    )

    # Mutation
    candidates.append(
        mutation_rule(
            x, lower, upper, rng
        )
    )

    # Archive-guided search
    if len(archive) > 0:

        leader_index = rng.integers(
            len(archive)
        )

        leader = archive[leader_index][0]

        weight = rng.uniform(0, 0.5)

        guided = x + weight * (leader - x)

        candidates.append(
            np.clip(guided, lower, upper)
        )

    evaluated = []

    for candidate in candidates:

        evaluated.append((
            candidate.copy(),
            evaluate(candidate, objective)
        ))

    current = (
        x.copy(),
        fitness[i]
    )

    options = [current] + evaluated

    survivors = nondominated(options)

    # Normalized objective selection
    F = np.array([
        p[1][0] for p in survivors
    ])

    fmin = F.min(axis=0)
    fmax = F.max(axis=0)

    normalized = (
        F - fmin
    ) / np.maximum(
        fmax - fmin, 1e-12
    )

    weights = rng.dirichlet(
        np.ones(F.shape[1])
    )

    scores = normalized @ weights

    selected = np.argmin(scores)

    return survivors[selected]


# ============================================================
# 11. PARALLEL CELLULAR AUTOMATA
# ============================================================

def MOMmCAA(

    problem="truss",
    population_size=50,
    iterations=1000,
    archive_capacity=50,
    parallel=True,
    workers=4,
    seed=42

):

    settings = PROBLEMS[problem]

    objective = settings["function"]

    lower = settings["lower"]
    upper = settings["upper"]

    dimension = len(lower)

    rng = np.random.default_rng(seed)

    # Initialize cells
    population = rng.uniform(
        lower,
        upper,
        (population_size, dimension)
    )

    fitness = [
        evaluate(x, objective)
        for x in population
    ]

    # Initialize Pareto archive
    initial = [
        (population[i].copy(), fitness[i])
        for i in range(population_size)
    ]

    archive = update_archive(
        [],
        initial,
        archive_capacity,
        rng=rng
    )

    history = []

    executor = (
        ThreadPoolExecutor(max_workers=workers)
        if parallel else None
    )

    try:

        for iteration in range(iterations):

            # Synchronous population snapshot
            old_population = population.copy()

            old_fitness = list(fitness)

            seeds = rng.integers(
                0,
                2**32 - 1,
                size=population_size,
                dtype=np.uint32
            )

            args = [
                (
                    i,
                    old_population,
                    old_fitness,
                    lower,
                    upper,
                    objective,
                    list(archive),
                    int(seeds[i])
                )
                for i in range(population_size)
            ]

            if parallel:

                results = list(
                    executor.map(
                        lambda a: evolve_cell(*a),
                        args
                    )
                )

            else:

                results = [
                    evolve_cell(*a)
                    for a in args
                ]

            # Update all cells together
            population = np.array([
                result[0] for result in results
            ])

            fitness = [
                result[1] for result in results
            ]

            # Update Pareto archive
            archive = update_archive(
                archive,
                results,
                archive_capacity,
                rng=rng
            )

            history.append(len(archive))

            # Reduced progress output
            if (iteration + 1) % 250 == 0:

                print(
                    f"Iteration {iteration+1}/{iterations} "
                    f"| Pareto solutions: {len(archive)}"
                )

    finally:

        if executor is not None:
            executor.shutdown(wait=True)

    return population, fitness, archive, history


# ============================================================
# 12. DISPLAY ONLY THREE REPRESENTATIVE SOLUTIONS
# ============================================================

def display_results(archive):

    if not archive:

        print("No Pareto solutions found.")

        return

    objectives = np.array([
        solution[1][0]
        for solution in archive
    ])

    # Best Objective 1
    best_f1_index = np.argmin(
        objectives[:, 0]
    )

    # Best Objective 2
    best_f2_index = np.argmin(
        objectives[:, 1]
    )

    # Balanced solution
    fmin = objectives.min(axis=0)

    fmax = objectives.max(axis=0)

    normalized = (
        objectives - fmin
    ) / np.maximum(
        fmax - fmin, 1e-12
    )

    balanced_index = np.argmin(
        np.linalg.norm(normalized, axis=1)
    )

    selected = {
        "Best Objective 1": best_f1_index,
        "Best Objective 2": best_f2_index,
        "Balanced Solution": balanced_index
    }

    print("\n" + "="*55)

    print("ENGINEERING OPTIMIZATION RESULTS")

    print("="*55)

    print(
        "Total Pareto solutions:",
        len(archive)
    )

    for name, index in selected.items():

        solution = archive[index]

        print("\n" + name)

        print(
            "Design Variables:",
            np.round(solution[0], 6)
        )

        print(
            "Objective Values:",
            np.round(solution[1][0], 8)
        )

        print(
            "Constraint Violation:",
            solution[1][1]
        )

    print("\n" + "="*55)

    print("OPTIMIZATION COMPLETED")

    print("="*55)


# ============================================================
# 13. SAVE ALL PARETO SOLUTIONS TO CSV
# ============================================================

def save_results(archive, problem):

    filename = problem + "_pareto_results.csv"

    with open(
        filename,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "z1", "z2", "z3", "z4",
            "Objective_1",
            "Objective_2",
            "Constraint_Violation"
        ])

        for solution in archive:

            writer.writerow(
                list(solution[0]) +
                list(solution[1][0]) +
                [solution[1][1]]
            )

    print("\nAll Pareto solutions saved to:", filename)


# ============================================================
# 14. PARETO FRONT GRAPH
# ============================================================

def plot_pareto(archive, problem):

    if not archive:
        return

    F = np.array([
        solution[1][0]
        for solution in archive
    ])

    plt.figure(figsize=(8, 6))

    plt.scatter(
        F[:, 0],
        F[:, 1],
        color="blue",
        edgecolors="black",
        s=40
    )

    plt.xlabel("Objective 1")

    plt.ylabel("Objective 2")

    plt.title(
        "Pareto Front - " + problem
    )

    plt.grid(True)

    plt.tight_layout()

    plt.show()


# ============================================================
# 15. CONVERGENCE GRAPH
# ============================================================

def plot_convergence(history):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history,
        color="red",
        linewidth=2
    )

    plt.xlabel("Iterations")

    plt.ylabel("Number of Pareto Solutions")

    plt.title("Pareto Archive Evolution")

    plt.grid(True)

    plt.tight_layout()

    plt.show()


# ============================================================
# 16. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    # Select problem:
    # "truss" or "brake"

    selected_problem = "truss"

    POPULATION_SIZE = 50

    ITERATIONS = 1000

    ARCHIVE_CAPACITY = 50

    PARALLEL = True

    WORKERS = 4

    SEED = 42

    print("\nENGINEERING DESIGN OPTIMIZATION")

    print("Selected problem:", selected_problem)

    print("Parallel execution:", PARALLEL)

    # Run optimization
    population, fitness, archive, history = MOMmCAA(

        problem=selected_problem,

        population_size=POPULATION_SIZE,

        iterations=ITERATIONS,

        archive_capacity=ARCHIVE_CAPACITY,

        parallel=PARALLEL,

        workers=WORKERS,

        seed=SEED

    )

    # Display selected solutions
    display_results(archive)

    # Save complete results
    save_results(
        archive,
        selected_problem
    )

    # Display graphs
    plot_pareto(
        archive,
        selected_problem
    )

    plot_convergence(history)
