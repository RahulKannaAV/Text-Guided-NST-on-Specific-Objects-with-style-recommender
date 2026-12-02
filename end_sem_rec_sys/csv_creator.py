import pandas as pd

movie_data = pd.read_csv('movies.dat', sep='::', engine='python', encoding='utf-8', encoding_errors='replace',
                        names = ['movie_id', "movie_name", "movie_genre"])

movie_data.to_csv("movies.csv", index=False)

rating_data = pd.read_csv('ratings.dat', sep='::', engine='python', encoding='utf-8', encoding_errors='replace',
                        names = ['user_id', "movie_id", "rating", "timestamp"])
rating_data.to_csv("ratings.csv", index=False)

user_data = pd.read_csv('users.dat', sep='::', engine='python', encoding='utf-8', encoding_errors='replace',
                        names = ['user_id', "gender", "age", "occupation", "zipcode"])
user_data.to_csv("users.csv", index=False)