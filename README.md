# Email spam classifier

A support vector machine that separates spam from real email, and sees through disguised words such as `fr3e` and `c.a.s.h`.

**[Try the live demo](https://swayam-spam-classifier.streamlit.app)**. It is on free hosting, so after a quiet spell it may ask you to
wake it up first.

![The spam classifier marking a disguised prize email as spam](docs/images/spam.png)

## What it does

Built on 6,046 real emails from the SpamAssassin public corpus, the classifier labels 98.6% of held-out emails correctly.
Spammers often misspell trigger words to slip past filters, so the text is cleaned before the model reads it:

| In the email | What the model reads | How |
|---|---|---|
| `fr3e` | `free` | look-alike characters replaced |
| `c.a.s.h` | `cash` | separators removed |
| `freeeee` | `free` | stretched letters collapsed |
| `mony` | `mony obfuscated_money` | close match to a known spam word, flagged |
| `v1agra` | `vlagra obfuscated_viagra` | characters replaced, then flagged |

The web page shows the verdict, the model's decision score and the cleaned text. The same classifier runs from the command
line on a text snippet or a raw `.eml` file.

## How it works

```mermaid
flowchart LR
    A[Raw email] --> B[Parse message,<br/>strip HTML]
    B --> C[Undo disguised words,<br/>flag misspellings]
    C --> D[TF-IDF vectors,<br/>words and word pairs]
    D --> E[Linear SVM]
    E --> F[Spam or not spam]
```

- **Parsing.** Raw messages are read with Python's `email` package and HTML bodies are reduced to text with BeautifulSoup.
  Links, addresses and long numbers become placeholder words.
- **Normalization.** Look-alike characters, separators and stretched letters are undone. The remaining words are compared
  with a list of common spam words, and near misses add an `obfuscated_` marker the model can learn from.
- **Classification.** A linear SVM is trained on TF-IDF vectors, with its regularization strength chosen by five-fold
  cross-validation.

## Results

Measured on a stratified 20% of the corpus that was kept out of training (1,210 emails):

| Metric | Score |
|---|---|
| Accuracy | 0.986 |
| Spam precision | 0.98 |
| Spam F1 | 0.98 |
| Spam recall | 0.97 |

The decision score shows which side of the SVM's dividing line an email falls on, and how far: above 0 is spam, below 0 is not. It
is not a probability.

![The spam classifier marking an ordinary mailing-list email as not spam](docs/images/not-spam.png)

## Built with

Python, scikit-learn, BeautifulSoup and Streamlit.

## Project structure

```
├── app.py                 web page
├── src/
│   ├── download_data.py   fetch and extract the corpus
│   ├── preprocess.py      parsing, cleaning, normalization
│   ├── train.py           training and evaluation
│   └── predict.py         command-line classifier
├── models/                trained classifier
└── static/                page style and fonts
```

## Setup

Requires Python 3.12. The trained model is included, so the page runs straight away.

```bash
git clone https://github.com/Swayam020/Email-Spam-Detection.git
cd Email-Spam-Detection
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To train it again from the original emails:

```bash
python -m src.download_data
python -m src.train
```

From the command line:

```
$ python -m src.predict --text "Congratulations! You have w0n a FR3E prize. Cl1ck here to claim your c.a.s.h now!!!"
prediction: spam  (decision score +0.462, positive = spam)
```

## Data and license

The emails come from the [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/): 1,896 spam and
4,150 legitimate messages, mostly from 2002, so the model can misjudge modern email. The code is released under the [MIT License](LICENSE).
