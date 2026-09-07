#T101 RAJDEEP M PARAB 
# AI Practical 9
# Aim: Implement Association Rule Mining using the Apriori Algorithm
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# 1. Load the dataset
file_path = (
    r"C:\Users\rajde\OneDrive\Rajdeep's File\AI"
    r"\AI_Practical-9 (ASR)\EdX_2013 Academic Year Courses.csv"
)

# cp1252 handles special characters commonly found in CSV files
df = pd.read_csv(file_path, encoding="cp1252")
print("Dataset loaded successfully.")
print("\nFirst five records:")
print(df.head())
print("\nDataset shape:")
print(df.shape)
print("\nColumn names:")
print(df.columns.tolist())

# 2. Select the course column
print("\nAvailable columns:")
for i, column in enumerate(df.columns):
    print(i, ":", column)
# Change this name if your dataset has a different course column
course_column = "Course"

if course_column not in df.columns:
    print("\nThe column 'Course' was not found.")
    # Select the first text column automatically
    text_columns = df.select_dtypes(
        include=["object"]
    ).columns
    if len(text_columns) == 0:
        raise ValueError(
            "No suitable text column was found in the dataset."
        )
    course_column = text_columns[0]
    print(
        "Using this text column instead:",
        course_column
    )

# 3. Prepare transactions
courses = df[course_column].dropna().astype(str)
transactions = []
for course in courses:
    course = course.strip()
    if course != "":
        transactions.append([course])
print("\nNumber of transactions:")
print(len(transactions))
print("\nSample transactions:")
print(transactions[:5])

# 4. Encode transactions
te = TransactionEncoder()
encoded_data = te.fit(
    transactions
).transform(transactions)

transaction_df = pd.DataFrame(
    encoded_data,
    columns=te.columns_
)
print("\nEncoded transaction data:")
print(transaction_df.head())

# 5. Generate frequent itemsets
frequent_itemsets = apriori(
    transaction_df,
    min_support=0.01,
    use_colnames=True
)
print("\nFrequent itemsets:")
print(frequent_itemsets)

# 6. Generate association rules
if len(frequent_itemsets) >= 2:
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=0.1
    )

    print("\nAssociation rules:")
    print(rules)
else:
    print(
        "\nNot enough frequent itemsets were found "
        "to generate association rules."
    )
    rules = pd.DataFrame()

# 7. Display important rule measures
if not rules.empty:
    selected_columns = [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift"
    ]
    print("\nImportant association rule measures:")
    print(rules[selected_columns])
    rules = rules.sort_values(
        by="lift",
        ascending=False
    )
    print("\nRules sorted by lift:")
    print(rules[selected_columns])

# 8. Display the best association rule
if not rules.empty:
    best_rule = rules.iloc[0]
    print("\nBest Association Rule:")
    print("Antecedent:", best_rule["antecedents"])
    print("Consequent:", best_rule["consequents"])
    print("Support:", best_rule["support"])
    print("Confidence:", best_rule["confidence"])
    print("Lift:", best_rule["lift"])

# 9. Plot frequent itemsets
if not frequent_itemsets.empty:
    plot_data = frequent_itemsets.copy()
    plot_data["itemsets"] = plot_data[
        "itemsets"
    ].apply(
        lambda x: ", ".join(list(x))
    )
    plot_data = plot_data.sort_values(
        by="support",
        ascending=False
    ).head(10)
    plt.figure(figsize=(10, 6))
    plt.bar(
        plot_data["itemsets"],
        plot_data["support"]
    )
    plt.xlabel("Frequent Itemsets")
    plt.ylabel("Support")
    plt.title("Top Frequent Itemsets")
    plt.xticks(
        rotation=45,
        ha="right"
    )
    plt.tight_layout()
    plt.show()

# 10. Plot association rules
if not rules.empty:
    plt.figure(figsize=(8, 6))
    plt.scatter(
        rules["support"],
        rules["confidence"],
        s=rules["lift"] * 50,
        alpha=0.7
    )
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.title("Association Rules: Support vs Confidence")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
print("\nProgram executed successfully.")
