"""Test questions. Each needs several separate facts, which is where fan-out should help.

keywords are a rough score: the share of them found in the answer (case-insensitive).
They check facts, not wording, so treat the score as a sanity check, not as real quality.
"""

QUESTIONS = [
    ("Which was first climbed earlier, Mount Everest or K2, and in which years?",
     ["1953", "1954"]),
    ("Who designed the Eiffel Tower, and when was the Statue of Liberty dedicated?",
     ["Eiffel", "1886"]),
    ("Compare the Nile and the Amazon: which continent is each river on?",
     ["Africa", "South America"]),
    ("In which years did Alan Turing and Ada Lovelace die?",
     ["1954", "1852"]),
    ("What are the capital cities of Australia, Canada and Brazil?",
     ["Canberra", "Ottawa", "Bras"]),
    ("Who wrote Pride and Prejudice, and who wrote Frankenstein?",
     ["Austen", "Shelley"]),
    ("When did Apollo 11 land on the Moon, who first walked on it, and when was Sputnik 1 launched?",
     ["1969", "Armstrong", "1957"]),
    ("Who discovered penicillin, who developed the first polio vaccine, and who proposed general relativity?",
     ["Fleming", "Salk", "Einstein"]),
    ("Which is the largest planet in the Solar System, which is the smallest, and which has the most known moons?",
     ["Jupiter", "Mercury", "Saturn"]),
    ("Who painted the Mona Lisa and who painted The Starry Night, and in which museums are they?",
     ["Leonardo", "Gogh", "Louvre", "Modern Art"]),
    ("In which cities were the 2008 and 2016 Summer Olympics held?",
     ["Beijing", "Rio"]),
    ("Who was the first woman to win a Nobel Prize, and in which fields did she win?",
     ["Curie", "Physics", "Chemistry"]),
]
