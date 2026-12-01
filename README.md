# Lab 3 — Deep Learning : modèles de séquences pour le NLP arabe

**Université Abdelmalek Essaadi — FST de Tanger — Master MBD**
**Encadrant :** Pr. ELAACHAK Lotfi
**Étudiant :** Ettanouti Achraf

## Objectif
Utiliser PyTorch pour construire des modèles de séquences appliqués au traitement du langage naturel :

1. **Classification** : prédire la pertinence (0 à 10) de textes arabes avec RNN, BiRNN, GRU et LSTM.
2. **Génération de texte** : fine-tuner un modèle GPT-2 arabe.

## Structure du dépôt
```
├── notebooks/
│   ├── Part1_Classification.ipynb
│   └── Part2_GPT2_Generation.ipynb
├── images/
├── requirements.txt
└── README.md
```

## Exécution
Ouvrir les notebooks dans Google Colab ou Kaggle (Internet activé, GPU recommandé) et exécuter les cellules dans l'ordre. En local : `pip install -r requirements.txt`.

---

## Partie 1 — Classification de pertinence

### 1. Collecte des données
Thème : **l'intelligence artificielle**. Collecte avec `requests` et `BeautifulSoup`.

| Source | Textes |
|---|---:|
| Wikipédia arabe (thème principal) | 527 |
| Wikipédia arabe (thèmes proches) | 536 |
| Wikipédia arabe (hors sujet) | 522 |
| Al Jazeera | 171 |
| BBC Arabic | 144 |
| Hespress | 61 |
| **Total** | **1961** |

### 2. Attribution des scores
Les scores (0–10) sont **générés automatiquement** : 50 % similarité TF-IDF (n-grammes de caractères) avec une description du thème, 50 % présence de mots-clés. Ils n'ont pas été corrigés manuellement.

![Distribution des scores](images/distribution_scores.png)

La distribution est déséquilibrée. Après discrétisation :

| Classe | Intervalle | Textes |
|---|---|---:|
| faible | score < 3,5 | 1505 |
| moyenne | 3,5 ≤ score < 6,5 | 207 |
| forte | score ≥ 6,5 | 249 |

### 3. Prétraitement
1. Suppression des diacritiques et du tatweel, normalisation des lettres
2. Suppression des caractères non arabes
3. Tokenisation par espaces
4. Suppression des stop words (NLTK)
5. Stemming (ISRI) et lemmatisation (Qalsadi) — **la lemmatisation est utilisée pour l'entraînement**
6. Discrétisation des scores en 3 classes
7. Encodage numérique (vocabulaire de 5391 entrées, longueur maximale 100)

Découpage **par article** pour éviter la fuite de données : 1401 train, 288 validation, 272 test.

### 4. Modèles et hyperparamètres
Couche d'embedding → couche récurrente → dropout → couche linéaire → sigmoïde. Entraînement en régression (perte MSE, optimiseur Adam, gradient clipping, early stopping). Recherche aléatoire : 10 configurations par architecture, sélection sur la validation.

| Modèle | Embedding | Hidden | Couches | Dropout | Learning rate | Batch | Weight decay |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNN | 200 | 256 | 1 | 0,3 | 0,0005 | 32 | 1e-5 |
| BiRNN | 100 | 64 | 2 | 0,5 | 0,003 | 64 | 1e-5 |
| GRU | 100 | 64 | 2 | 0,3 | 0,003 | 32 | 1e-5 |
| LSTM | 100 | 128 | 2 | 0,3 | 0,0005 | 32 | 1e-5 |

![Courbes d'apprentissage](images/courbes_apprentissage.png)

### 5. Résultats sur le test

| Modèle | MSE | RMSE | MAE | R² | Accuracy | F1 macro | BLEU | Paramètres |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | 5,976 | 2,445 | 1,620 | 0,364 | 0,776 | 0,586 | 0,825 | 1 195 705 |
| BiRNN | 3,892 | 1,973 | 1,292 | 0,586 | 0,754 | 0,592 | 0,921 | 585 309 |
| **GRU** | **1,520** | **1,233** | **0,782** | **0,838** | **0,846** | **0,738** | 0,902 | 595 997 |
| LSTM | 2,264 | 1,505 | 0,975 | 0,759 | 0,794 | 0,644 | 0,929 | 789 085 |
| Baseline (moyenne) | 10,185 | 3,191 | 2,388 | -0,085 | 0,680 | 0,270 | — | — |

![Erreurs sur le test](images/erreurs_test.png)

![Matrices de confusion](images/matrices_confusion.png)

### 6. Analyse
- **Le GRU est le meilleur modèle** sur la validation et sur le test (MSE, MAE, R², accuracy, F1).
- Le **LSTM** arrive deuxième. Les architectures à portes (GRU, LSTM) dépassent nettement les RNN simples.
- Le **BiRNN** réduit l'erreur par rapport au RNN (MSE 3,89 contre 5,98), mais son accuracy est légèrement plus faible.
- Le **RNN** montre un écart important entre train et validation, avec une validation instable.
- L'**accuracy seule est trompeuse** : la baseline atteint 0,68 en prédisant toujours « faible ». Le F1 macro est plus informatif.
- La classe **moyenne** est la plus difficile (GRU : 21 textes bien classés sur 36).
- Le **BLEU** n'est pas adapté à cette tâche : il est calculé sur la suite des classes prédites, et classe le LSTM devant le GRU alors que le GRU fait moins d'erreurs.

Exemples avec le GRU :

| Phrase | Score prédit |
|---|---:|
| تستخدم الشبكات العصبية العميقة في تطوير أنظمة الذكاء الاصطناعي | 8,19 |
| فاز الفريق بمباراة كرة القدم بهدفين مقابل هدف | 0,65 |

---

## Partie 2 — Génération de texte avec GPT-2

### 1. Modèle
**AraGPT2** (`aubmindlab/aragpt2-base`, 135 M paramètres), modèle d'architecture GPT-2 pré-entraîné en arabe, chargé avec `transformers` (successeur de `pytorch-transformers`).

### 2. Dataset personnalisé
Paragraphes de Wikipédia arabe sur l'intelligence artificielle et des thèmes liés, collectés dans le notebook.

| | Train | Validation |
|---|---:|---:|
| Textes | 1291 | 156 |
| Blocs (128 tokens max.) | 1524 | 182 |

### 3. Fine-tuning
5 époques, batch 8, AdamW (learning rate 5e-5, weight decay 0,01), warmup linéaire, gradient clipping. Le modèle ayant la plus faible perte de validation est conservé.

| Époque | Perte train | Perte validation | Perplexité |
|---:|---:|---:|---:|
| 0 (avant) | — | — | 257,64 |
| 1 | 6,643 | 4,971 | 144,11 |
| 2 | 5,074 | 4,845 | 127,10 |
| 3 | 4,677 | 4,825 | 124,55 |
| **4** | 4,449 | 4,825 | **124,52** |
| 5 | 4,309 | 4,831 | 125,35 |

![Pertes GPT-2](images/gpt2_pertes.png)

La perplexité est divisée par environ 2. La validation stagne à partir de l'époque 3, alors que la perte d'entraînement continue de baisser : début de surapprentissage. La perplexité est mesurée sur le jeu de validation, qui a aussi servi à choisir le modèle (pas de jeu de test séparé).

### 4. Génération après fine-tuning

> **الذكاء الاصطناعي هو** تخصص يركز على تحليل البيانات من أجل التعرف على الأنماط و الرموز وتصنيفها، ويهدف إلى وضع حلول قابلة للقياس.

> **يساعد التعلم العميق على** معالجة البيانات بشكل أكثر عمقا، حيث يقوم المستخدمون بمعالجات اللغة الطبيعية في مجموعات البيانات. [...]

> **في المستقبل ستصبح الروبوتات** المتحركة قادرة على أداء وظائف جديدة في البيئات المختلفة، مما يقلل من احتمال الإصابة بمرض السرطان.

### 5. Analyse
- Sur les exemples observés, le style devient plus encyclopédique et plus proche du thème. Avant fine-tuning, un texte dérivait par exemple vers une liste de devises.
- Le texte reste parfois **incohérent ou faux** (lien entre robots et cancer dans le 3ᵉ exemple).
- À température 0,6 et 0,8, le texte reste proche du sujet ; à 1,1, il est plus confus.

---

## Limites et améliorations
- Scores automatiques : la partie 1 mesure la capacité à imiter la règle de notation, pas un jugement humain. Une annotation manuelle est nécessaire.
- Classes déséquilibrées : essayer une pondération de la perte ou collecter plus de textes pertinents.
- Une seule graine aléatoire et seulement 10 essais par modèle.
- Comparer lemmatisation, stemming et texte sans réduction.
- Utiliser des embeddings arabes pré-entraînés (AraVec, fastText).
- Partie 2 : agrandir le dataset et ajouter un jeu de test.

## Synthèse des apprentissages
Ce lab m'a permis de parcourir une chaîne NLP complète : collecte de textes par scraping, prétraitement de l'arabe, encodage, entraînement et évaluation avec PyTorch. J'ai observé que les portes du GRU et du LSTM donnent de meilleurs résultats que le RNN simple sur ces données, et que le choix des métriques est essentiel avec des classes déséquilibrées. J'ai aussi appris à fine-tuner un modèle pré-entraîné, à lire la perplexité et à repérer le surapprentissage. Enfin, un texte fluide généré par un modèle n'est pas forcément exact.

## Outils
Python, PyTorch, Transformers, BeautifulSoup, NLTK, Qalsadi, scikit-learn, pandas, matplotlib, Google Colab / Kaggle.

## Références
- [AraGPT2](https://huggingface.co/aubmindlab/aragpt2-base)
- [Tutoriel de fine-tuning GPT-2 indiqué dans l'énoncé](https://gist.github.com/mf1024/3df214d2f17f3dcc56450ddf0d5a4cd7)
