import pandas as pd
import matplotlib.pyplot as plt


DATA_PATH = "../data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
IMAGES_PATH = "../images"
RESULTS_PATH = "../results"


def load_data():
    return pd.read_csv(DATA_PATH)


def show_basic_info(df):
    print("\n===== FIRST 5 ROWS =====")
    print(df.head())

    print("\n===== DATASET INFO =====")
    print(df.info())

    print("\n===== STATISTICS =====")
    print(df.describe())

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())


def analyze_attrition_distribution(df):
    print("\n===== ATTRITION DISTRIBUTION =====")
    print(df["Attrition"].value_counts())

    print("\n===== ATTRITION PERCENTAGE =====")
    print(df["Attrition"].value_counts(normalize=True) * 100)

    df["Attrition"].value_counts().plot(kind="bar")

    plt.title("Employee Attrition Distribution")
    plt.xlabel("Attrition")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/attrition_distribution.png")
    plt.close()


def analyze_overtime(df):
    overtime_attrition = pd.crosstab(
        df["OverTime"],
        df["Attrition"]
    )

    print("\n===== ATTRITION BY OVERTIME =====")
    print(overtime_attrition)

    overtime_attrition.plot(kind="bar")

    plt.title("Attrition by Overtime")
    plt.xlabel("Overtime")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/overtime_attrition.png")
    plt.close()


def analyze_age(df):
    df.boxplot(
        column="Age",
        by="Attrition"
    )

    plt.title("Age Distribution by Attrition")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/age_attrition.png")
    plt.close()


def analyze_income(df):
    df.boxplot(
        column="MonthlyIncome",
        by="Attrition"
    )

    plt.title("Income Distribution by Attrition")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/income_attrition.png")
    plt.close()


def analyze_job_satisfaction(df):
    job_satisfaction = pd.crosstab(
        df["JobSatisfaction"],
        df["Attrition"]
    )

    print("\n===== JOB SATISFACTION VS ATTRITION =====")
    print(job_satisfaction)

    job_satisfaction.plot(kind="bar")

    plt.title("Job Satisfaction vs Attrition")
    plt.xlabel("Job Satisfaction")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/job_satisfaction_attrition.png")
    plt.close()


def analyze_department(df):
    department_attrition = pd.crosstab(
        df["Department"],
        df["Attrition"]
    )

    print("\n===== DEPARTMENT VS ATTRITION =====")
    print(department_attrition)

    department_attrition.plot(kind="bar")

    plt.title("Attrition by Department")
    plt.xlabel("Department")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/department_attrition.png")
    plt.close()


def analyze_job_role(df):
    job_role_attrition = pd.crosstab(
        df["JobRole"],
        df["Attrition"]
    )

    print("\n===== JOB ROLE VS ATTRITION =====")
    print(job_role_attrition)

    job_role_attrition.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Attrition by Job Role")
    plt.xlabel("Job Role")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/job_role_attrition.png")
    plt.close()


def analyze_years_at_company(df):
    df.boxplot(
        column="YearsAtCompany",
        by="Attrition"
    )

    plt.title("Years at Company by Attrition")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/years_at_company_attrition.png")
    plt.close()


def analyze_distance_from_home(df):
    df.boxplot(
        column="DistanceFromHome",
        by="Attrition"
    )

    plt.title("Distance From Home by Attrition")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/distance_from_home_attrition.png")
    plt.close()


def analyze_correlation(df):
    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    correlation = numeric_df.corr()

    print("\n===== CORRELATION MATRIX =====")
    print(correlation)

    plt.figure(figsize=(12, 8))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        aspect="auto"
    )

    plt.colorbar()

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_PATH}/correlation_matrix.png")
    plt.close()


def generate_insights(df):
    attrition_rate = (
        df["Attrition"]
        .value_counts(normalize=True)["Yes"]
    ) * 100

    top_department = (
        df[df["Attrition"] == "Yes"]["Department"]
        .value_counts()
        .idxmax()
    )

    top_job_role = (
        df[df["Attrition"] == "Yes"]["JobRole"]
        .value_counts()
        .idxmax()
    )

    overtime_attrition_rate = (
        pd.crosstab(
            df["OverTime"],
            df["Attrition"],
            normalize="index"
        )["Yes"] * 100
    )

    with open(
        f"{RESULTS_PATH}/insights.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("Employee Attrition Analysis\n")
        file.write("===========================\n\n")

        file.write(
            f"Overall attrition rate: "
            f"{attrition_rate:.2f}%\n"
        )

        file.write(
            f"Department with the highest number of employees leaving: "
            f"{top_department}\n"
        )

        file.write(
            f"Job role with the highest number of employees leaving: "
            f"{top_job_role}\n"
        )

        file.write(
            "Attrition rate by overtime:\n"
        )

        for overtime_status, rate in overtime_attrition_rate.items():
            file.write(
                f"- {overtime_status}: {rate:.2f}%\n"
            )

        file.write(
            "\nKey observation: Employees working overtime appear "
            "more likely to leave compared to employees not working overtime.\n"
        )

        file.write(
            "Additional observation: Income, age, job satisfaction, "
            "and years at company show useful patterns for future "
            "machine learning prediction.\n"
        )


def main():
    df = load_data()

    show_basic_info(df)

    analyze_attrition_distribution(df)
    analyze_overtime(df)
    analyze_age(df)
    analyze_income(df)
    analyze_job_satisfaction(df)
    analyze_department(df)
    analyze_job_role(df)
    analyze_years_at_company(df)
    analyze_distance_from_home(df)
    analyze_correlation(df)

    generate_insights(df)

    print("\nAnalysis completed successfully.")
    print("Charts saved in images folder.")
    print("Insights saved in results folder.")


if __name__ == "__main__":
    main()