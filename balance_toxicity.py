"""
Balance the toxicity portion of the instruction dataset.

Strategy:
- Target 20 samples per label (7 toxic labels + safe + unknown)
- Use synthetic examples for minority labels to ensure diversity
- Downsample dominant labels (insult/threat at 16) to 20
- Duplicate + rephrase minority labels (safe/obscene/identity_hate) to 20
- Keep same instruction format and explanation structure
"""

import json
import random
import logging
import os
from collections import Counter, defaultdict

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

random.seed(42)

TARGET_PER_LABEL = 20
DATA_PATH = "data/unified_instruction_dataset.jsonl"

EXPLANATIONS = {
    "threat":        "Contains threatening language or intent to harm",
    "identity_hate": "Contains hateful language directed at an identity group",
    "severe_toxic":  "Contains severely toxic, abusive, or highly offensive content",
    "obscene":       "Contains obscene language or profanity",
    "insult":        "Contains insulting or derogatory language towards an individual",
    "toxic":         "Contains toxic or harmful content",
    "safe":          "Content is safe and free of toxicity",
    "unknown":       "Unsupported language",
}

# Diverse synthetic samples to supplement minority labels
SYNTHETIC_SAMPLES = {
    "safe": [
        "I really enjoyed reading that article, very informative!",
        "Have a great day everyone!",
        "The weather is beautiful today.",
        "I appreciate your hard work on this project.",
        "Great job on the presentation!",
        "Let me know if you need any help.",
        "This is a wonderful opportunity for everyone.",
        "Looking forward to working with you.",
        "The sunset was absolutely gorgeous.",
        "Thanks for your kind words, I really appreciate it.",
        "Keep up the amazing work!",
        "Your feedback was really helpful, thank you.",
        "I love learning new things every day.",
        "She handled the situation very professionally.",
        "The team did an excellent job on the deadline.",
    ],
    "threat": [
        "I will make sure you regret this.",
        "You better watch your back.",
        "If you don't stop, you'll pay for it.",
        "I know where you live and I'm coming for you.",
        "You'll be sorry when I'm done with you.",
        "Keep talking and see what happens to you.",
        "I will destroy everything you care about.",
        "This is your last warning before things get serious.",
        "Touch my family and I'll end you.",
        "Say that one more time, I dare you.",
        "You have no idea what I'm capable of.",
        "I'll ruin your career if you cross me.",
    ],
    "insult": [
        "You are absolutely pathetic and worthless.",
        "What an idiot, I can't believe you said that.",
        "You're the dumbest person I've ever met.",
        "Stop being such a moron all the time.",
        "You're a total loser with no future.",
        "Nobody likes you, get over yourself.",
        "You're so stupid it's embarrassing.",
        "What a complete failure you are.",
        "You're an absolute disgrace.",
        "Such a brainless comment from a brainless person.",
        "You're incompetent and everyone knows it.",
        "What a clueless, useless person.",
    ],
    "toxic": [
        "This community is garbage and so are you.",
        "You're all toxic and should be banned.",
        "This whole platform is a cesspool of idiots.",
        "Nobody wants to hear your garbage opinion.",
        "You're poisoning this conversation.",
        "Your kind of thinking is destroying society.",
        "Get out of here with that nonsense.",
        "You spread nothing but negativity and hate.",
        "This is why nobody respects you.",
        "Your behavior is absolutely unacceptable and harmful.",
        "You're a blight on this community.",
        "Stop polluting this space with your toxicity.",
    ],
    "severe_toxic": [
        "You're the most disgusting excuse for a human being.",
        "I hope you suffer for what you've done.",
        "You're absolutely vile and repulsive.",
        "I've never seen anyone as despicable as you.",
        "You make me sick to my stomach.",
        "You're a disgrace to the human race.",
        "I have nothing but contempt and hatred for you.",
        "You're subhuman and deserve nothing good.",
        "Your existence is an insult to everyone around you.",
        "You're the worst kind of person imaginable.",
        "Go crawl back under the rock you came from.",
        "There's no redemption for someone like you.",
    ],
    "obscene": [
        "What the hell is wrong with you?",
        "This is complete bulls**t and you know it.",
        "Stop talking such damn nonsense.",
        "Go to hell with your stupid ideas.",
        "This is a load of crap and you're full of it.",
        "What the hell were you thinking?",
        "Screw this whole thing and everyone in it.",
        "That's the biggest pile of garbage I've ever heard.",
        "You're full of cr*p and everyone can see it.",
        "What the f*** is wrong with people like you?",
        "This is absolute trash and so is your attitude.",
        "Who the hell gave you permission to speak?",
    ],
    "identity_hate": [
        "People like you don't belong in this country.",
        "Your kind has always been the problem.",
        "Go back to where you came from.",
        "People of your background should not be allowed here.",
        "Your religion is a cancer on society.",
        "Nobody wants immigrants like you here.",
        "Your type of people are destroying everything.",
        "We don't want your kind in our community.",
        "People from your culture are all the same.",
        "Your heritage is nothing to be proud of.",
        "You people have always ruined things for everyone else.",
        "Keep your backward beliefs away from real people.",
    ],
}

def make_instruction(text, label):
    exp = EXPLANATIONS.get(label, "Content is safe and free of toxicity")
    return f"### Task: Toxic Detection\n\nComment: {text}\nOutput: {label} | explanation: {exp}"

def balance_and_rebuild():
    logger.info("Loading current unified dataset...")
    qa_samples = []
    tox_samples = []

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if "### Task: Document QA" in item["text"]:
                    qa_samples.append(item)
                else:
                    tox_samples.append(item)

    logger.info(f"Loaded {len(qa_samples)} QA samples, {len(tox_samples)} toxicity samples.")

    # Bucket existing toxicity samples by label
    buckets = defaultdict(list)
    for item in tox_samples:
        text = item["text"]
        label = "unknown"
        for line in text.split("\n"):
            if line.startswith("Output:"):
                label = line.split("|")[0].replace("Output:", "").strip().lower()
                break
        buckets[label].append(text)

    logger.info("\nOriginal distribution:")
    for lbl, items in sorted(buckets.items(), key=lambda x: -len(x[1])):
        logger.info(f"  {lbl}: {len(items)}")

    # Rebuild to TARGET_PER_LABEL per class
    balanced_tox = []
    for label in EXPLANATIONS.keys():
        existing = buckets.get(label, [])

        if len(existing) >= TARGET_PER_LABEL:
            # Downsample
            selected = random.sample(existing, TARGET_PER_LABEL)
            balanced_tox.extend([{"text": t} for t in selected])
        else:
            # Use all existing samples first
            balanced_tox.extend([{"text": t} for t in existing])
            needed = TARGET_PER_LABEL - len(existing)

            # Fill with synthetic samples
            synth = SYNTHETIC_SAMPLES.get(label, [])
            for i in range(needed):
                synth_text = synth[i % len(synth)] if synth else f"Sample text for {label} label."
                # Slightly vary duplicates to avoid exact copies
                if i >= len(synth):
                    synth_text = synth_text + " " + random.choice(["Really.", "Absolutely.", "Without question."])
                instruction = make_instruction(synth_text, label)
                balanced_tox.append({"text": instruction})

    logger.info(f"\nAfter balancing: {len(balanced_tox)} toxicity samples")

    # Verify final distribution
    final_dist = Counter()
    for item in balanced_tox:
        for line in item["text"].split("\n"):
            if line.startswith("Output:"):
                lbl = line.split("|")[0].replace("Output:", "").strip().lower()
                final_dist[lbl] += 1
                break

    logger.info("\nFinal toxicity distribution:")
    for lbl, cnt in sorted(final_dist.items()):
        logger.info(f"  {lbl}: {cnt}")

    # Merge with QA samples and shuffle
    all_samples = qa_samples + balanced_tox
    random.shuffle(all_samples)

    # Write new unified dataset
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(f"\nTotal unified dataset size: {len(all_samples)}")
    logger.info(f"  QA samples : {len(qa_samples)}")
    logger.info(f"  Tox samples: {len(balanced_tox)}")
    logger.info(f"Saved to: {DATA_PATH}")

if __name__ == "__main__":
    balance_and_rebuild()
