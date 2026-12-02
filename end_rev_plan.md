Relation to normal recommendation system



Users -> Content Images (cat1, cat2, dog3 etc.)

Movie Genres -> Evaluation Metrics (Pixel, Color, Semantic)

Movies -> Styles (tanjore, madhubani, sketch etc.)



From movie lens 1m dataset



https://www.kaggle.com/datasets/odedgolden/movielens-1m-dataset?select=README



users.csv => user details alongside their features (in our project, it should be our content image features)

movies.csv => movie details with their genres (in our project, style name with the evaluation metric results where they were good)

ratings.csv => user alongside movie id and the rating (in our project, content\_img\_id, style\_img\_id, evaluation\_metric and finally their score)







DELVE DEEP : A Deep Learning Based Approach for Context-Aware Multi-Criteria Recommender Systems

DATASET structure

Reference: https://www.kaggle.com/datasets/irecsys/itmrec?select=group.csv



https://pdfs.semanticscholar.org/d76b/847cf5b8907a3e5c46366d085f713aef2787.pdf

IMP: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=\&arnumber=10599258

https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=\&arnumber=11222648





Content\_Image\_ID Style\_Image\_ID Evaluation Metric  Score

&#x09;C1 		S1 		E1 	   score

&#x09;C1 		S1 		E2 	   score

&#x09;C1 		S1 		E3 	   score

&#x09;C1 		S2 		E1 	   score

&#x09;C1 		S2 		E2 	   score

&#x09;C1 		S2 		E3 	   score



convert it into 2D matrix (Context\_Image\_ID, Context\_ID) where Context\_ID consists of (Style\_Image\_ID, Eval\_Metric)



Inference: We pass (C, E) as input to predict the score. In the backend, we'll check for each style image ID S

Output will be

(C, S1, E) => 0.95 (score), (C, S2, E) => 0.76 (score) ..... We just extract S1, S2 etc and return the output with score.

