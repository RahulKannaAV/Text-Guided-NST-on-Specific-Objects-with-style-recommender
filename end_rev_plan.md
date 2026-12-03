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







Paintings to search



India has a huge range of painting traditions. Here are the main ones, grouped by type.



\*\*Folk and tribal styles\*\*

\- \*\*Madhubani (Mithila):\*\* Bihar. Bold lines, bright colors, and detailed patterns, often depicting gods, nature, and weddings.

\- \*\*Warli:\*\* Maharashtra. Simple white figures (circles, triangles) on mud-colored backgrounds, showing daily tribal life.

\- \*\*Gond:\*\* Madhya Pradesh. Animals and trees filled with dots and dashes.

\- \*\*Pattachitra:\*\* Odisha and West Bengal. Cloth scrolls with mythological stories and strong outlines.

\- \*\*Kalamkari:\*\* Andhra Pradesh. Hand-painted or block-printed cloth using natural dyes.

\- \*\*Kalighat:\*\* Kolkata. Bold, stylized paintings from the 19th century, often of gods and social satire.

\- \*\*Phad:\*\* Rajasthan. Long narrative scrolls telling folk epics.

\- \*\*Cheriyal scrolls:\*\* Telangana. Vertical storytelling scrolls in vivid red.

\- \*\*Saura:\*\* Odisha. Tribal wall art with ritual motifs.

\- \*\*Pithora:\*\* Gujarat and Madhya Pradesh. Ritual wall paintings of horses and deities.

\- \*\*Mandana:\*\* Rajasthan and Madhya Pradesh. Geometric floor and wall designs.

\- \*\*Thangka:\*\* Himalayan regions (Sikkim, Ladakh, Arunachal). Buddhist scroll paintings.



\*\*South Indian classical styles\*\*

\- \*\*Tanjore (Thanjavur):\*\* Tamil Nadu. Rich colors, gold foil, and gemstone inlay, mostly depicting Hindu deities.

\- \*\*Mysore painting:\*\* Karnataka. Delicate and refined, with gesso work and gold leaf.

\- \*\*Lepakshi murals:\*\* Andhra Pradesh. Temple murals from the Vijayanagara period.

\- \*\*Kerala murals:\*\* Temple and palace walls using bold natural pigments.



\*\*Miniature and court styles\*\*

\- \*\*Mughal:\*\* Persian-influenced court scenes, portraits, and hunting and battle subjects.

\- \*\*Rajput:\*\* Includes Mewar, Bundi, Kota, Kishangarh, and Marwar schools. Romantic and devotional themes.

\- \*\*Pahari:\*\* Includes Kangra, Basohli, and Guler. Known for lyrical, soft depictions of Radha-Krishna.

\- \*\*Deccani:\*\* Hyderabad, Bijapur, and Golconda. Rich colors and a distinct Persian-Indian blend.

\- \*\*Pala:\*\* Eastern India. Early Buddhist manuscript illustrations.

\- \*\*Jain miniatures:\*\* Manuscript illustrations with angular figures.



\*\*Ancient and cave paintings\*\*

\- \*\*Ajanta and Ellora murals:\*\* Buddhist and Hindu cave art.

\- \*\*Bagh caves\*\* and \*\*Sittanavasal:\*\* Early mural traditions.

\- \*\*Bhimbetka rock paintings:\*\* Prehistoric.



\*\*Modern and colonial era\*\*

\- \*\*Raja Ravi Varma:\*\* Kerala. Blended European realism with Indian mythology and made god-images popular through oleograph prints.

\- \*\*Company school:\*\* Indian artists painting for the British East India Company, focused on natural history and everyday life.

\- \*\*Bengal School:\*\* Abanindranath Tagore, Nandalal Bose, and others, reviving Indian tradition and a pan-Asian style.

\- \*\*Progressive Artists' Group:\*\* M.F. Husain, S.H. Raza, F.N. Souza, and others, shaping Indian modernism.



If you want, I can go deeper on any one of these, such as Tanjore techniques or how to tell Madhubani from Warli.





