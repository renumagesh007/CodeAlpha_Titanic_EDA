# CodeAlpha_EDA

**CodeAlpha Data Analytics Internship – Task 2: Exploratory Data Analysis**

An end-to-end exploratory data analysis of the **Titanic passenger dataset** using Python. The project starts with clear analytical questions, cleans the data, explores it with univariate, bivariate and multivariate analysis, and ends with evidence-backed answers.

---

## Dataset

| Property      | Details                                                                 |
|---------------|-------------------------------------------------------------------------|
| Name          | Titanic passenger data                                                  |
| Source        | Loaded via `seaborn.load_dataset("titanic")` and cached as `titanic.csv` |
| Size          | 891 passengers × 15 columns                                             |
| Target column | `survived` (0 = did not survive, 1 = survived)                          |

**Key columns:** `pclass` (ticket class), `sex`, `age`, `sibsp` / `parch` (family aboard), `fare`, `embark_town`, `deck`.

**Data quality issues found:**

| Issue                                   | Handling                                                                 |
|-----------------------------------------|--------------------------------------------------------------------------|
| `age` missing for 177 rows (19.9%)      | Filled with the median age of the passenger's sex + class group          |
| `embarked` / `embark_town` missing (2)  | Filled with the most common port (Southampton)                           |
| `deck` missing for 688 rows (77.2%)     | Too sparse to impute; labelled `"Unknown"`                               |
| 107 exact duplicate rows                | **Kept** – there is no passenger ID, so identical rows can be different people |
| Redundant columns (`alive`, `class`)    | Dropped (duplicate `survived` and `pclass`)                              |
| Highly skewed `fare` (skewness 4.79)    | Added `fare_log` (skewness 0.39) for analysis                            |

**Engineered features:** `family_size`, `age_group`, `fare_log`, `sex_code`.

---

## Key Questions

1. What was the overall survival rate, and did it differ by sex?
2. Did passenger class (a proxy for wealth/status) affect survival?
3. Did age matter – were children more likely to survive?
4. Did fare paid or port of embarkation relate to survival?
5. Did travelling alone or with family change the chance of survival?

---

## Methodology

1. **Data structure** – `.shape`, `.info()`, `.describe()`, data types
2. **Cleaning** – missing values, duplicates, redundant columns, feature engineering
3. **Univariate analysis** – histograms, skewness checks, count plots
4. **Outlier detection** – boxplots and the 1.5 × IQR rule (outliers were found to be genuine, e.g. luxury suites, so they were kept)
5. **Bivariate analysis** – survival rate by sex, class, age group, port and family size
6. **Multivariate analysis** – two-factor heatmaps and a correlation matrix
7. **Insights** – findings printed to the console and summarised below

---

## Libraries Used

`pandas` · `numpy` · `matplotlib` · `seaborn`

---

## How to Run

```bash
git clone https://github.com/<your-username>/CodeAlpha_EDA.git
cd CodeAlpha_EDA
pip install -r requirements.txt
python eda_analysis.py
```

The first run needs an internet connection to download the dataset (it is then cached as `titanic.csv`). All charts are saved to the `visuals/` folder and the full analysis is printed to the console.

### Project Structure

```
CodeAlpha_EDA/
├── eda_analysis.py       # Complete EDA script
├── titanic.csv           # Cached dataset
├── requirements.txt      # Dependencies
├── visuals/              # Generated charts (PNG)
└── README.md
```

---

## Visual Insights

### 1. Distributions
![Distributions](visuals/01_univariate_distributions.png)

Most passengers were in 3rd class (491), male (577) and boarded at Southampton (644). Age is roughly bell-shaped with a young-adult peak, while fare is heavily right-skewed – a log transform fixes this.

### 2. Outliers
![Outliers](visuals/02_outlier_boxplots.png)

The IQR rule flags 116 fare outliers, 33 age outliers and 91 family-size outliers. The extreme fares (up to £512) belong to 1st-class suites, so they are real data and were kept.

### 3. Survival by Category
![Survival by category](visuals/03_survival_by_category.png)

Survival was 74.2% for women vs 18.9% for men, and 63.0% / 47.3% / 24.2% for 1st / 2nd / 3rd class.

### 4. Age and Fare vs Survival
![Age and fare](visuals/04_age_fare_vs_survival.png)

Survivors paid a higher median fare (26.0 vs 10.5), and young children are visibly over-represented among survivors.

### 5. Family Size
![Family size](visuals/05_survival_by_family_size.png)

Small families (2–4 people) had the best survival; solo travellers and large families (5+) did worse.

### 6. Multivariate Heatmaps
![Multivariate heatmaps](visuals/06_multivariate_heatmaps.png)

Sex and class interact strongly: 96.8% of 1st-class women survived versus 13.5% of 3rd-class men.

### 7. Correlation Heatmap
![Correlation heatmap](visuals/07_correlation_heatmap.png)

Sex (+0.54), class (−0.34) and fare (+0.26) show the strongest correlations with survival.

---

## Answers to the Key Questions

| # | Question | Finding |
|---|----------|---------|
| 1 | Overall survival and sex | **38.4%** survived overall. Women survived at **74.2%** vs **18.9%** for men – sex was the strongest predictor. |
| 2 | Passenger class | Survival fell sharply with class: **63.0%** (1st), **47.3%** (2nd), **24.2%** (3rd). Even among women, 3rd class (50.0%) trailed 1st class (96.8%). |
| 3 | Age | Linear correlation with age is weak (−0.06), but children aged 0–12 survived at **58.0%**. Boys survived at 56.8% vs 16.3% for older males – a clear "women and children first" pattern. |
| 4 | Fare and port | Survivors paid a median fare of 26.0 vs 10.5. Cherbourg had the highest survival (55.4%), but 51% of its passengers were in 1st class (vs 20% at Southampton), so port and fare largely reflect class. |
| 5 | Family | Small families (2–4) survived at **57.9%**, solo travellers at **30.4%**, large families (5+) at **16.1%**. 77% of solo travellers were men, so sex is a confounder: solo women (79%) did as well as women with family (71%), while family helped men (16% → 27%). |

---

## Conclusion

Survival on the Titanic was driven mainly by **who a passenger was**: sex, ticket class and age explained most of the variation, and their combination mattered most. A 1st- or 2nd-class woman had over a 92% chance of survival, while a 3rd-class man had about 13.5%. Fare and embarkation port looked influential on their own but mostly reflected ticket class, and the apparent benefit of travelling with family was partly caused by the gender mix of solo travellers.

**Limitations:** The dataset has no passenger ID, so duplicates cannot be verified. Some groups are small (e.g. seniors, families of 5+), so their rates should be interpreted with caution. Age was imputed for about 20% of passengers.

**Next steps:** Build a classification model (logistic regression or random forest) using `sex`, `pclass`, `age` and `family_size`, and evaluate it with cross-validation.

---

## Author

**Renumagesh P**
B.Tech Computer Science and Business Systems, VSB Engineering College
Data Analytics Intern – CodeAlpha
