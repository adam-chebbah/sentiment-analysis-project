import pandas as pd
import ast

df = pd.read_csv("../Data_annotation/comments.csv")


df['triplets_count'] = df['annotation'].apply(
    lambda x: len(ast.literal_eval(x)) if pd.notna(x) else x
)

# print(df.triplets_count)

# print(f"""
# Total number of scraped comment: {df.shape[0]}
# Total nbr of comments hold triplets: {df[df.triplets_count > 0].shape[0]}
# total number of triplets: {df.triplets_count.sum()}
# """)

# print(df.triplets_count.value_counts())

# print(df.comment_text.str.len().corr(df.triplets_count))


print(df[df.comment_text.str.contains("Ayo Ub")])


df.loc[883,]