"""
CodeAlpha Data Analytics Internship - Task 2: Exploratory Data Analysis (EDA)
=============================================================================

Dataset : Titanic passenger data (891 passengers, 15 columns) - a classic,
          real-world dataset loaded through seaborn.

The analysis follows a standard EDA workflow:
    0. Formulate analytical questions
    1. Understand the data structure
    2. Clean the data (missing values, duplicates, feature engineering)
    3. Univariate analysis  (one variable at a time)
    4. Bivariate analysis   (two variables)
    5. Multivariate analysis (three or more variables)
    6. Outlier detection
    7. Key insights that answer the questions from step 0

All charts are saved as PNG files inside the `visuals/` folder.

Usage:
    python eda_analysis.py
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")  # draw charts to files; no pop-up windows needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
LOCAL_DATA_FILE = "titanic.csv"   # cached copy of the dataset
VISUALS_DIR = "visuals"           # folder where charts are saved
SEX_PALETTE = {"female": "#d6604d", "male": "#4393c3"}
SURVIVAL_PALETTE = {0: "#b2182b", 1: "#2166ac"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
os.makedirs(VISUALS_DIR, exist_ok=True)


def section(title: str) -> None:
    """Print a clearly visible section header to the console."""
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_chart(fig, filename: str) -> None:
    """Save a matplotlib figure into the visuals folder and close it."""
    path = os.path.join(VISUALS_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved chart -> {path}")


# =========================================================================== #
# STEP 0: ANALYTICAL QUESTIONS
# =========================================================================== #
section("STEP 0: ANALYTICAL QUESTIONS")
QUESTIONS = [
    "Q1. What was the overall survival rate, and did it differ by sex?",
    "Q2. Did passenger class (a proxy for wealth/status) affect survival?",
    "Q3. Did age matter - were children more likely to survive?",
    "Q4. Did fare paid or port of embarkation relate to survival?",
    "Q5. Did travelling alone or with family change the chance of survival?",
]
for question in QUESTIONS:
    print(question)


# =========================================================================== #
# STEP 1: LOAD DATA AND UNDERSTAND ITS STRUCTURE
# =========================================================================== #
section("STEP 1: DATA STRUCTURE")


def load_data() -> pd.DataFrame:
    """Load Titanic data from a local CSV, or download it once and cache it."""
    try:
        if os.path.exists(LOCAL_DATA_FILE):
            print(f"Loading local file '{LOCAL_DATA_FILE}'")
            return pd.read_csv(LOCAL_DATA_FILE)
        print("Downloading Titanic dataset via seaborn (needs internet)...")
        data = sns.load_dataset("titanic")
        data.to_csv(LOCAL_DATA_FILE, index=False)  # cache for next time
        return data
    except Exception as err:
        raise SystemExit(
            f"Could not load the dataset: {err}\n"
            f"Tip: connect to the internet once, or place a '{LOCAL_DATA_FILE}' "
            "file next to this script."
        )


df = load_data()

print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())
print("\nData types and non-null counts (.info()):")
df.info()
print("\nSummary statistics - numeric columns (.describe()):")
print(df.describe().round(2))
print("\nSummary statistics - categorical columns:")
print(df.describe(include=["object", "category", "bool"]))


# =========================================================================== #
# STEP 2: DATA CLEANING
# =========================================================================== #
section("STEP 2: DATA CLEANING")

# --- 2a. Missing values ----------------------------------------------------
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
missing_table = pd.DataFrame({"missing": missing, "percent": missing_pct})
print("Missing values (columns that have any):")
print(missing_table[missing_table["missing"] > 0])

# --- 2b. Duplicates --------------------------------------------------------
dup_count = df.duplicated().sum()
print(f"\nExact duplicate rows: {dup_count}")
print(
    "Note: this dataset has no unique passenger ID, so identical rows can be\n"
    "different people with the same attributes (e.g. several 3rd-class males\n"
    "aged 22 paying the same fare). They are therefore KEPT, not dropped."
)

# --- 2c. Treat the missing values -----------------------------------------
df_clean = df.copy()

# 'age' (~20% missing): fill with the median age of the passenger's own
# sex + class group - more realistic than one global average.
df_clean["age"] = df_clean.groupby(["sex", "pclass"])["age"].transform(
    lambda s: s.fillna(s.median())
)

# 'embarked' / 'embark_town' (2 missing): fill with the most common value.
for col in ["embarked", "embark_town"]:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

# 'deck' (~77% missing): too sparse to impute, so mark it as "Unknown".
df_clean["deck"] = df_clean["deck"].astype(object).fillna("Unknown")

# --- 2d. Remove redundant columns -----------------------------------------
# 'alive' duplicates 'survived'; 'class' duplicates 'pclass'.
df_clean = df_clean.drop(columns=["alive", "class"], errors="ignore")

# --- 2e. Feature engineering ----------------------------------------------
df_clean["family_size"] = df_clean["sibsp"] + df_clean["parch"] + 1
df_clean["age_group"] = pd.cut(
    df_clean["age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child (0-12)", "Teen (13-18)", "Young Adult (19-35)",
            "Adult (36-60)", "Senior (60+)"],
)
df_clean["fare_log"] = np.log1p(df_clean["fare"])  # tames the skewed fares
df_clean["sex_code"] = (df_clean["sex"] == "female").astype(int)  # for correlation

print(f"\nMissing values after cleaning: {int(df_clean.isnull().sum().sum())}")
print("New features created: family_size, age_group, fare_log, sex_code")


# =========================================================================== #
# STEP 3: UNIVARIATE ANALYSIS (one variable at a time)
# =========================================================================== #
section("STEP 3: UNIVARIATE ANALYSIS")

print(f"Skewness of age : {df_clean['age'].skew():.2f}")
print(f"Skewness of fare: {df_clean['fare'].skew():.2f}  (strongly right-skewed)")
print(f"Skewness of log(fare): {df_clean['fare_log'].skew():.2f}")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Univariate Analysis: Distributions of Key Variables",
             fontsize=16, fontweight="bold")

sns.histplot(df_clean["age"], bins=30, kde=True, color="#4393c3", ax=axes[0, 0])
axes[0, 0].set_title("Age Distribution")
axes[0, 0].set_xlabel("Age (years)")
axes[0, 0].set_ylabel("Number of passengers")

sns.histplot(df_clean["fare"], bins=40, kde=True, color="#d6604d", ax=axes[0, 1])
axes[0, 1].set_title("Fare Distribution (right-skewed)")
axes[0, 1].set_xlabel("Fare (pounds)")
axes[0, 1].set_ylabel("Number of passengers")

sns.histplot(df_clean["fare_log"], bins=30, kde=True, color="#762a83", ax=axes[0, 2])
axes[0, 2].set_title("Log-Transformed Fare (more symmetric)")
axes[0, 2].set_xlabel("log(1 + fare)")
axes[0, 2].set_ylabel("Number of passengers")

sns.countplot(x="pclass", data=df_clean, color="#5aae61", ax=axes[1, 0])
axes[1, 0].set_title("Passengers by Class")
axes[1, 0].set_xlabel("Passenger class (1 = highest)")
axes[1, 0].set_ylabel("Number of passengers")

sns.countplot(x="sex", data=df_clean, hue="sex", palette=SEX_PALETTE,
              legend=False, ax=axes[1, 1])
axes[1, 1].set_title("Passengers by Sex")
axes[1, 1].set_xlabel("Sex")
axes[1, 1].set_ylabel("Number of passengers")

sns.countplot(x="embark_town", data=df_clean, color="#f4a582", ax=axes[1, 2])
axes[1, 2].set_title("Passengers by Port of Embarkation")
axes[1, 2].set_xlabel("Embarkation port")
axes[1, 2].set_ylabel("Number of passengers")

# Add count labels on top of every bar chart in the figure.
for ax in [axes[1, 0], axes[1, 1], axes[1, 2]]:
    for container in ax.containers:
        ax.bar_label(container, padding=2)

save_chart(fig, "01_univariate_distributions.png")


# =========================================================================== #
# STEP 4: OUTLIER DETECTION (boxplots + IQR rule)
# =========================================================================== #
section("STEP 4: OUTLIER DETECTION")


def iqr_outliers(series: pd.Series) -> tuple:
    """Return (count, lower_bound, upper_bound) using the 1.5 x IQR rule."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum()), lower, upper


for col in ["age", "fare", "family_size"]:
    n_out, low, high = iqr_outliers(df_clean[col])
    print(f"{col:12s}: {n_out:3d} outliers outside [{low:.1f}, {high:.1f}]")

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
fig.suptitle("Outlier Detection with Boxplots", fontsize=16, fontweight="bold")

sns.boxplot(y=df_clean["age"], color="#92c5de", ax=axes[0])
axes[0].set_title("Age")
axes[0].set_ylabel("Age (years)")

sns.boxplot(y=df_clean["fare"], color="#f4a582", ax=axes[1])
axes[1].set_title("Fare (extreme high-value outliers)")
axes[1].set_ylabel("Fare (pounds)")

sns.boxplot(x="pclass", y="fare", data=df_clean, color="#b8e186", ax=axes[2])
axes[2].set_yscale("log")
axes[2].set_title("Fare by Class (log scale)")
axes[2].set_xlabel("Passenger class")
axes[2].set_ylabel("Fare (pounds, log scale)")

save_chart(fig, "02_outlier_boxplots.png")

# Decision: outliers are REAL data (first-class suites cost far more), not
# errors, so they are kept. The log-transformed fare is used where needed.
print("\nDecision: outliers are genuine (e.g. luxury suites), so they are kept.")


# =========================================================================== #
# STEP 5: BIVARIATE ANALYSIS (each variable vs survival)
# =========================================================================== #
section("STEP 5: BIVARIATE ANALYSIS - SURVIVAL RATES")

overall_rate = df_clean["survived"].mean() * 100
print(f"Overall survival rate: {overall_rate:.1f}%")

by_sex = df_clean.groupby("sex")["survived"].mean().mul(100).round(1)
by_class = df_clean.groupby("pclass")["survived"].mean().mul(100).round(1)
by_age = (df_clean.groupby("age_group", observed=True)["survived"]
          .mean().mul(100).round(1))
by_port = df_clean.groupby("embark_town")["survived"].mean().mul(100).round(1)
by_alone = df_clean.groupby("alone")["survived"].mean().mul(100).round(1)

print("\nSurvival rate (%) by sex:\n", by_sex.to_string())
print("\nSurvival rate (%) by class:\n", by_class.to_string())
print("\nSurvival rate (%) by age group:\n", by_age.to_string())
print("\nSurvival rate (%) by embarkation port:\n", by_port.to_string())
print("\nSurvival rate (%) travelling alone (True) vs with family (False):\n",
      by_alone.to_string())


def rate_bar(ax, data: pd.Series, title: str, xlabel: str, color: str) -> None:
    """Draw a labelled bar chart of survival rates for one category."""
    sns.barplot(x=data.index.astype(str), y=data.values, color=color, ax=ax)
    ax.axhline(overall_rate, color="black", linestyle="--", linewidth=1,
               label=f"Overall ({overall_rate:.0f}%)")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Survival rate (%)")
    ax.set_ylim(0, 100)
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=2)
    ax.legend(loc="upper right")


fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("Bivariate Analysis: Survival Rate by Category",
             fontsize=16, fontweight="bold")
rate_bar(axes[0, 0], by_sex, "Survival by Sex", "Sex", "#d6604d")
rate_bar(axes[0, 1], by_class, "Survival by Passenger Class",
         "Passenger class (1 = highest)", "#4393c3")
rate_bar(axes[1, 0], by_age, "Survival by Age Group", "Age group", "#5aae61")
axes[1, 0].tick_params(axis="x", rotation=15)
rate_bar(axes[1, 1], by_port, "Survival by Embarkation Port", "Port", "#f4a582")
save_chart(fig, "03_survival_by_category.png")

# --- Numeric variables vs survival ----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle("Age and Fare Compared Between Survivors and Non-Survivors",
             fontsize=15, fontweight="bold")

sns.violinplot(x="survived", y="age", data=df_clean, hue="survived",
               palette=SURVIVAL_PALETTE, legend=False, inner="quartile",
               ax=axes[0])
axes[0].set_xticks([0, 1], ["Did not survive", "Survived"])
axes[0].set_title("Age Distribution by Survival")
axes[0].set_xlabel("")
axes[0].set_ylabel("Age (years)")

sns.boxplot(x="survived", y="fare_log", data=df_clean, hue="survived",
            palette=SURVIVAL_PALETTE, legend=False, ax=axes[1])
axes[1].set_xticks([0, 1], ["Did not survive", "Survived"])
axes[1].set_title("Fare Paid by Survival (log scale)")
axes[1].set_xlabel("")
axes[1].set_ylabel("log(1 + fare)")
save_chart(fig, "04_age_fare_vs_survival.png")

# --- Family size -----------------------------------------------------------
family_rate = df_clean.groupby("family_size")["survived"].agg(["mean", "count"])
family_rate["mean"] = (family_rate["mean"] * 100).round(1)
print("\nSurvival rate (%) by family size:")
print(family_rate.rename(columns={"mean": "survival_%", "count": "passengers"}))

fig, ax = plt.subplots(figsize=(10, 5.5))
sns.barplot(x=family_rate.index, y=family_rate["mean"], color="#9970ab", ax=ax)
ax.axhline(overall_rate, color="black", linestyle="--", linewidth=1,
           label=f"Overall ({overall_rate:.0f}%)")
ax.set_title("Survival Rate by Family Size", fontsize=14, fontweight="bold")
ax.set_xlabel("Family size (including the passenger)")
ax.set_ylabel("Survival rate (%)")
ax.bar_label(ax.containers[0], fmt="%.0f%%", padding=2)
ax.legend()
save_chart(fig, "05_survival_by_family_size.png")


# =========================================================================== #
# STEP 6: MULTIVARIATE ANALYSIS
# =========================================================================== #
section("STEP 6: MULTIVARIATE ANALYSIS")

# --- 6a. Survival by sex AND class ----------------------------------------
sex_class = (df_clean.pivot_table(values="survived", index="sex",
                                  columns="pclass", aggfunc="mean") * 100).round(1)
print("Survival rate (%) by sex and class:")
print(sex_class)

# --- 6b. Survival by age group AND sex ------------------------------------
age_sex = (df_clean.pivot_table(values="survived", index="age_group",
                                columns="sex", aggfunc="mean", observed=True) * 100).round(1)
print("\nSurvival rate (%) by age group and sex:")
print(age_sex)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
fig.suptitle("Multivariate Analysis: Survival Rate (%) Across Two Factors",
             fontsize=15, fontweight="bold")
sns.heatmap(sex_class, annot=True, fmt=".1f", cmap="RdYlBu", vmin=0, vmax=100,
            cbar_kws={"label": "Survival rate (%)"}, ax=axes[0])
axes[0].set_title("Sex x Passenger Class")
axes[0].set_xlabel("Passenger class")
axes[0].set_ylabel("Sex")

sns.heatmap(age_sex, annot=True, fmt=".1f", cmap="RdYlBu", vmin=0, vmax=100,
            cbar_kws={"label": "Survival rate (%)"}, ax=axes[1])
axes[1].set_title("Age Group x Sex")
axes[1].set_xlabel("Sex")
axes[1].set_ylabel("Age group")
save_chart(fig, "06_multivariate_heatmaps.png")

# --- 6c. Correlation heatmap ----------------------------------------------
corr_cols = ["survived", "pclass", "sex_code", "age", "sibsp", "parch",
             "fare", "family_size"]
corr = df_clean[corr_cols].corr()
print("\nCorrelation of each numeric variable with survival:")
print(corr["survived"].drop("survived").sort_values().round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr, dtype=bool))  # hide the duplicate upper half
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, square=True, linewidths=0.5,
            cbar_kws={"label": "Pearson correlation"}, ax=ax)
ax.set_title("Correlation Heatmap (sex_code: 1 = female)",
             fontsize=14, fontweight="bold")
save_chart(fig, "07_correlation_heatmap.png")


# =========================================================================== #
# STEP 7: KEY INSIGHTS
# =========================================================================== #
section("STEP 7: KEY INSIGHTS - ANSWERS TO OUR QUESTIONS")

fare_median_surv = df_clean.groupby("survived")["fare"].median()
child_rate = by_age.get("Child (0-12)", np.nan)
adult_rate = by_age.get("Adult (36-60)", np.nan)
boys = age_sex.loc["Child (0-12)", "male"]
men_other = df_clean[(df_clean["sex"] == "male") & (df_clean["age"] > 12)]["survived"].mean() * 100

# Port vs class: share of each port's passengers who travelled 1st class.
first_share = df_clean.groupby("embark_town")["pclass"].apply(lambda s: (s == 1).mean() * 100)

# Family size: compare overall AND within each sex, because solo travellers
# were mostly men - sex is a confounding variable.
small_fam = df_clean[df_clean["family_size"].between(2, 4)]["survived"].mean() * 100
solo = df_clean[df_clean["family_size"] == 1]["survived"].mean() * 100
large_fam = df_clean[df_clean["family_size"] >= 5]["survived"].mean() * 100
solo_male_share = df_clean[df_clean["family_size"] == 1]["sex"].eq("male").mean() * 100
solo_by_sex = df_clean[df_clean["family_size"] == 1].groupby("sex")["survived"].mean() * 100
fam_by_sex = df_clean[df_clean["family_size"] > 1].groupby("sex")["survived"].mean() * 100

insights = [
    f"Q1 - Overall survival was {overall_rate:.1f}%. Women survived at "
    f"{by_sex['female']}% versus {by_sex['male']}% for men - sex is the "
    f"strongest single predictor (correlation with survival: "
    f"{corr.loc['survived', 'sex_code']:.2f}).",

    f"Q2 - Class mattered a great deal: survival was {by_class[1]}% in 1st "
    f"class, {by_class[2]}% in 2nd and only {by_class[3]}% in 3rd. Even among "
    f"women, 3rd-class survival ({sex_class.loc['female', 3]}%) was far below "
    f"1st-class ({sex_class.loc['female', 1]}%).",

    f"Q3 - Age has a weak linear correlation with survival "
    f"({corr.loc['survived', 'age']:.2f}), but the effect is concentrated in "
    f"children: those aged 0-12 survived at {child_rate}% versus {adult_rate}% "
    f"for adults aged 36-60. Boys had a {boys}% survival rate compared with "
    f"{men_other:.1f}% for older males - a clear 'women and children first' "
    f"pattern. (Small groups such as senior women should be read with caution.)",

    f"Q4 - Survivors paid a median fare of {fare_median_surv[1]:.1f} versus "
    f"{fare_median_surv[0]:.1f}. Cherbourg passengers survived most "
    f"({by_port['Cherbourg']}%), but {first_share['Cherbourg']:.0f}% of them "
    f"were in 1st class (vs {first_share['Southampton']:.0f}% at Southampton), "
    f"so port and fare mostly reflect passenger class rather than acting "
    f"independently.",

    f"Q5 - Passengers in small families (2-4 people) survived at "
    f"{small_fam:.1f}%, solo travellers at {solo:.1f}%, and large families "
    f"(5+) at only {large_fam:.1f}%. However, {solo_male_share:.0f}% of solo "
    f"travellers were men, which drags their rate down: solo women survived at "
    f"{solo_by_sex['female']:.0f}% vs {fam_by_sex['female']:.0f}% for women "
    f"with family, while solo men survived at {solo_by_sex['male']:.0f}% vs "
    f"{fam_by_sex['male']:.0f}%. So small families helped men more than women, "
    f"and the effect is much smaller than that of sex or class.",
]

for insight in insights:
    print(f"\n* {insight}")

print("\n--- Actionable takeaways ---")
print("1. Survival depended heavily on who you were: sex, class and age "
      "explain most of the variation.")
print("2. Combined effects matter: a 1st/2nd-class woman had a very high "
      "chance, a 3rd-class man a very low one.")
print("3. Fare is heavily skewed with genuine outliers - use log(fare) for "
      "any modelling.")
print("4. Next step: build a classification model (e.g. logistic regression "
      "or random forest) using sex, pclass, age, and family_size.")
print(f"\nEDA complete. Charts are in the '{VISUALS_DIR}/' folder.")
