import json
import logging
import os
from datasets import Dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_qa_dataset():
    documents_data = [
        {
            "text": "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation. Python is dynamically typed and garbage-collected. It supports multiple programming paradigms, including structured, object-oriented and functional programming. It was created by Guido van Rossum and first released in 1991.",
            "qa": [
                {"q": "What is Python?", "a": "Python is a high-level, general-purpose programming language."},
                {"q": "What does Python's design philosophy emphasize?", "a": "Its design philosophy emphasizes code readability with the use of significant indentation."},
                {"q": "How is memory managed in Python?", "a": "Python is garbage-collected."},
                {"q": "Who created Python?", "a": "It was created by Guido van Rossum."},
                {"q": "When was Python first released?", "a": "It was first released in 1991."},
                {"q": "Does Python support functional programming?", "a": "Yes, it supports multiple programming paradigms, including structured, object-oriented and functional programming."},
                {"q": "Why is indentation important in Python?", "a": "Indentation is important because Python's design philosophy emphasizes code readability with the use of significant indentation."},
                {"q": "Is Python statically typed?", "a": "No, Python is dynamically typed."}
            ]
        },
        {
            "text": "Photosynthesis is a process used by plants, algae and certain bacteria to harness energy from sunlight and turn it into chemical energy. Here, the light energy is used to convert water, carbon dioxide, and minerals into oxygen and energy-rich organic compounds. The process always begins when energy from light is absorbed by proteins called reaction centers that contain green chlorophyll pigments.",
            "qa": [
                {"q": "What is photosynthesis?", "a": "Photosynthesis is a process used by plants, algae and certain bacteria to harness energy from sunlight and turn it into chemical energy."},
                {"q": "What organisms use photosynthesis?", "a": "Plants, algae and certain bacteria use photosynthesis."},
                {"q": "What are the inputs for photosynthesis?", "a": "The inputs are light energy, water, carbon dioxide, and minerals."},
                {"q": "What are the outputs of photosynthesis?", "a": "The outputs are oxygen and energy-rich organic compounds."},
                {"q": "What absorbs the light energy during the process?", "a": "Energy from light is absorbed by proteins called reaction centers."},
                {"q": "What pigments are found in the reaction centers?", "a": "The reaction centers contain green chlorophyll pigments."},
                {"q": "Why do plants need carbon dioxide?", "a": "They use carbon dioxide, along with water and minerals, to convert light energy into oxygen and energy-rich organic compounds."},
                {"q": "How does the process of photosynthesis begin?", "a": "The process always begins when energy from light is absorbed by proteins called reaction centers."}
            ]
        },
        {
            "text": "Le Louvre est le musée le plus visité au monde. Il est situé au cœur de Paris, en France, sur la rive droite de la Seine. Avant de devenir un musée en 1793, le Louvre était un palais royal. La célèbre peinture de Léonard de Vinci, La Joconde, est exposée au Louvre.",
            "qa": [
                {"q": "Quel est le musée le plus visité au monde?", "a": "Le Louvre est le musée le plus visité au monde."},
                {"q": "Où est situé le Louvre?", "a": "Il est situé au cœur de Paris, en France, sur la rive droite de la Seine."},
                {"q": "Que fut le Louvre avant de devenir un musée?", "a": "Avant de devenir un musée en 1793, le Louvre était un palais royal."},
                {"q": "En quelle année le Louvre est-il devenu un musée?", "a": "Il est devenu un musée en 1793."},
                {"q": "Quelle célèbre peinture est exposée au Louvre?", "a": "La célèbre peinture de Léonard de Vinci, La Joconde, est exposée au Louvre."},
                {"q": "Sur quelle rive de la Seine se trouve le Louvre?", "a": "Il est situé sur la rive droite de la Seine."},
                {"q": "Qui a peint La Joconde?", "a": "Léonard de Vinci a peint La Joconde."}
            ]
        },
        {
            "text": "The Moon is Earth's only natural satellite. It orbits at an average distance of 384,400 km. Its gravitational pull is the main driver of Earth's tides. The Moon is a rocky body that lacks a significant atmosphere, hydrosphere, or magnetic field. The first human to walk on the Moon was Neil Armstrong in 1969 during the Apollo 11 mission.",
            "qa": [
                {"q": "What is the Moon?", "a": "The Moon is Earth's only natural satellite."},
                {"q": "What is the average distance of the Moon from Earth?", "a": "It orbits at an average distance of 384,400 km."},
                {"q": "What drives Earth's tides?", "a": "The Moon's gravitational pull is the main driver of Earth's tides."},
                {"q": "Does the Moon have an atmosphere?", "a": "No, the Moon is a rocky body that lacks a significant atmosphere."},
                {"q": "Does the Moon have a magnetic field?", "a": "No, it lacks a significant magnetic field."},
                {"q": "Who was the first human to walk on the Moon?", "a": "The first human to walk on the Moon was Neil Armstrong."},
                {"q": "In what year did someone first walk on the Moon?", "a": "The first human walked on the Moon in 1969."},
                {"q": "Which mission successfully landed the first human on the Moon?", "a": "The Apollo 11 mission successfully landed the first human on the Moon."},
                {"q": "Why doesn't the Moon have weather?", "a": "The Moon lacks a significant atmosphere, which means it doesn't have weather."}
            ]
        },
        {
            "text": "",
            "qa": []
        },
        {
            "text": "Max is a golden retriever. He loves bones.",
            "qa": [
                {"q": "What kind of dog is Max?", "a": "Max is a golden retriever."},
                {"q": "What does Max love?", "a": "He loves bones."},
                {"q": "Is Max a cat?", "a": "No, Max is a golden retriever."}
            ]
        },
        {
            "text": "Water boils at 100 degrees Celsius at sea level. However, at higher altitudes, the boiling point of water decreases due to lower atmospheric pressure. For example, in Denver, Colorado, water boils at around 95 degrees Celsius. This means that cooking pasta in Denver takes longer than it does in Miami.",
            "qa": [
                {"q": "At what temperature does water boil at sea level?", "a": "Water boils at 100 degrees Celsius at sea level."},
                {"q": "Why does the boiling point of water decrease at higher altitudes?", "a": "The boiling point of water decreases due to lower atmospheric pressure."},
                {"q": "What is the boiling point of water in Denver, Colorado?", "a": "In Denver, Colorado, water boils at around 95 degrees Celsius."},
                {"q": "Why does cooking pasta take longer in Denver?", "a": "Cooking pasta in Denver takes longer because water boils at a lower temperature (around 95 degrees Celsius)."},
                {"q": "Where does water boil faster, Denver or Miami?", "a": "Water boils at a higher temperature in Miami (sea level), so it cooks pasta faster than in Denver."}
            ]
        },
        {
            "text": "Machine learning is a field of study in artificial intelligence that focuses on the use of data and algorithms to imitate the way that humans learn, gradually improving its accuracy. It is widely used in applications like email filtering, computer vision, and medicine. Unlike traditional programming where explicit rules are coded, machine learning relies on patterns and inference.",
            "qa": [
                {"q": "What is machine learning?", "a": "Machine learning is a field of study in artificial intelligence that focuses on the use of data and algorithms to imitate the way that humans learn, gradually improving its accuracy."},
                {"q": "What does machine learning focus on?", "a": "It focuses on the use of data and algorithms to imitate the way that humans learn."},
                {"q": "What are some applications of machine learning?", "a": "It is widely used in applications like email filtering, computer vision, and medicine."},
                {"q": "How does machine learning differ from traditional programming?", "a": "Unlike traditional programming where explicit rules are coded, machine learning relies on patterns and inference."},
                {"q": "Does machine learning use explicit rules?", "a": "No, it relies on patterns and inference."}
            ]
        },
        {
            "text": "   ",
            "qa": []
        },
        {
            "text": "El Sol es una estrella de tipo-G de la secuencia principal y comprende alrededor del 99,86% de la masa del sistema solar. La energía solar es vital para la vida en la Tierra. Se formó hace aproximadamente 4600 millones de años a partir del colapso gravitacional de la materia dentro de una región de una gran nube molecular.",
            "qa": [
                {"q": "¿Qué tipo de estrella es el Sol?", "a": "El Sol es una estrella de tipo-G de la secuencia principal."},
                {"q": "¿Qué porcentaje de la masa del sistema solar comprende el Sol?", "a": "Comprende alrededor del 99,86% de la masa del sistema solar."},
                {"q": "¿Por qué es importante la energía solar?", "a": "La energía solar es vital para la vida en la Tierra."},
                {"q": "¿Cuándo se formó el Sol?", "a": "Se formó hace aproximadamente 4600 millones de años."},
                {"q": "¿Cómo se formó el Sol?", "a": "A partir del colapso gravitacional de la materia dentro de una región de una gran nube molecular."}
            ]
        },
        {
            "text": "The Industrial Revolution was the transition to new manufacturing processes in Great Britain, continental Europe, and the United States. This transition included going from hand production methods to machines, new chemical manufacturing and iron production processes. It began around 1760 and lasted until sometime between 1820 and 1840. The textile industry was the first to use modern production methods.",
            "qa": [
                {"q": "What was the Industrial Revolution?", "a": "The Industrial Revolution was the transition to new manufacturing processes in Great Britain, continental Europe, and the United States."},
                {"q": "What changes occurred during this transition?", "a": "This transition included going from hand production methods to machines, new chemical manufacturing and iron production processes."},
                {"q": "When did the Industrial Revolution begin?", "a": "It began around 1760."},
                {"q": "When did the Industrial Revolution end?", "a": "It lasted until sometime between 1820 and 1840."},
                {"q": "Which industry was the first to use modern production methods?", "a": "The textile industry was the first to use modern production methods."},
                {"q": "Did the Industrial Revolution only happen in Great Britain?", "a": "No, it also happened in continental Europe and the United States."},
                {"q": "Were machines used before the Industrial Revolution?", "a": "Before the transition, hand production methods were primarily used."}
            ]
        },
        {
            "text": "Renewable energy is energy derived from natural sources that are replenished at a higher rate than they are consumed. Sunlight and wind, for example, are such sources that are constantly being replenished. Fossil fuels - coal, oil and gas - on the other hand, are non-renewable resources that take hundreds of millions of years to form.",
            "qa": [
                {"q": "What is renewable energy?", "a": "Renewable energy is energy derived from natural sources that are replenished at a higher rate than they are consumed."},
                {"q": "What are some examples of renewable energy sources?", "a": "Sunlight and wind are examples of renewable energy sources."},
                {"q": "What are fossil fuels?", "a": "Fossil fuels are non-renewable resources."},
                {"q": "Name three examples of fossil fuels.", "a": "Coal, oil and gas are examples of fossil fuels."},
                {"q": "How long do fossil fuels take to form?", "a": "They take hundreds of millions of years to form."},
                {"q": "Why are sunlight and wind considered renewable?", "a": "Because they are constantly being replenished at a higher rate than they are consumed."}
            ]
        },
        {
            "text": "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape it. The boundary of no escape is called the event horizon. Although it has no locally detectable features according to general relativity, it acts as an ideal black body reflecting no light. The first black hole ever discovered was Cygnus X-1.",
            "qa": [
                {"q": "What is a black hole?", "a": "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape it."},
                {"q": "What is the event horizon?", "a": "The boundary of no escape is called the event horizon."},
                {"q": "Can light escape from a black hole?", "a": "No, gravity is so strong that nothing, not even light, can escape it."},
                {"q": "How does a black hole act according to general relativity?", "a": "It acts as an ideal black body reflecting no light."},
                {"q": "What was the first black hole ever discovered?", "a": "The first black hole ever discovered was Cygnus X-1."},
                {"q": "Does general relativity predict detectable features at the event horizon?", "a": "No, it has no locally detectable features according to general relativity."}
            ]
        },
        {
            "text": "The quick brown fox jumps over the lazy dog.",
            "qa": [
                {"q": "What color is the fox?", "a": "The fox is brown."},
                {"q": "What does the fox do?", "a": "The fox jumps over the lazy dog."},
                {"q": "How is the dog described?", "a": "The dog is lazy."}
            ]
        },
        {
            "text": "Mount Everest is Earth's highest mountain above sea level, located in the Mahalangur Himal sub-range of the Himalayas. The China–Nepal border runs across its summit point. Its elevation of 8,848.86 m was most recently established in 2020 by the Nepali and Chinese authorities. Tenzing Norgay and Edmund Hillary made the first official ascent of Everest in 1953.",
            "qa": [
                {"q": "What is Mount Everest?", "a": "Mount Everest is Earth's highest mountain above sea level."},
                {"q": "Where is Mount Everest located?", "a": "It is located in the Mahalangur Himal sub-range of the Himalayas."},
                {"q": "What countries border Mount Everest's summit?", "a": "The China–Nepal border runs across its summit point."},
                {"q": "What is the elevation of Mount Everest?", "a": "Its elevation is 8,848.86 m."},
                {"q": "When was the most recent elevation established?", "a": "It was most recently established in 2020 by the Nepali and Chinese authorities."},
                {"q": "Who made the first official ascent of Everest?", "a": "Tenzing Norgay and Edmund Hillary made the first official ascent."},
                {"q": "In what year was the first official ascent?", "a": "The first official ascent was in 1953."}
            ]
        },
        {
            "text": "DNA, or deoxyribonucleic acid, is a molecule that carries the genetic instructions used in growth, development, functioning, and reproduction of all known living organisms and many viruses. The DNA molecule consists of two strands that wind around each other like a twisted ladder, known as a double helix. The rungs of the ladder are made of pairs of nitrogenous bases.",
            "qa": [
                {"q": "What does DNA stand for?", "a": "DNA stands for deoxyribonucleic acid."},
                {"q": "What is the function of DNA?", "a": "It is a molecule that carries the genetic instructions used in growth, development, functioning, and reproduction."},
                {"q": "Do viruses have DNA?", "a": "Yes, it is used in many viruses."},
                {"q": "What is the shape of a DNA molecule called?", "a": "It is known as a double helix."},
                {"q": "What do the two strands of DNA wind around like?", "a": "They wind around each other like a twisted ladder."},
                {"q": "What are the rungs of the DNA ladder made of?", "a": "The rungs of the ladder are made of pairs of nitrogenous bases."}
            ]
        },
        {
            "text": "The Internet is a global system of interconnected computer networks that uses the Internet protocol suite (TCP/IP) to communicate between networks and devices. It is a network of networks that consists of private, public, academic, business, and government networks. The origins of the Internet date back to the development of packet switching and research commissioned by the United States Department of Defense in the 1960s to enable time-sharing of computers.",
            "qa": [
                {"q": "What is the Internet?", "a": "The Internet is a global system of interconnected computer networks."},
                {"q": "What protocol suite does the Internet use?", "a": "It uses the Internet protocol suite (TCP/IP)."},
                {"q": "What types of networks make up the Internet?", "a": "It consists of private, public, academic, business, and government networks."},
                {"q": "When do the origins of the Internet date back to?", "a": "The origins date back to the 1960s."},
                {"q": "What technology development helped originate the Internet?", "a": "The development of packet switching helped originate the Internet."},
                {"q": "Who commissioned the research that led to the Internet?", "a": "The United States Department of Defense commissioned the research."},
                {"q": "What was the initial purpose of the research?", "a": "To enable time-sharing of computers."},
                {"q": "Is the Internet a single network?", "a": "No, it is a network of networks."}
            ]
        },
        {
            "text": "Gravity, or gravitation, is a natural phenomenon by which all things with mass or energy are brought toward one another. On Earth, gravity gives weight to physical objects, and the Moon's gravity causes the tides of the oceans. The gravitational attraction of the original gaseous matter present in the Universe caused it to begin coalescing and forming stars and galaxies.",
            "qa": [
                {"q": "What is gravity?", "a": "Gravity is a natural phenomenon by which all things with mass or energy are brought toward one another."},
                {"q": "What does gravity do to physical objects on Earth?", "a": "On Earth, gravity gives weight to physical objects."},
                {"q": "What causes the tides of the oceans?", "a": "The Moon's gravity causes the tides of the oceans."},
                {"q": "What role did gravity play in the early Universe?", "a": "The gravitational attraction of the original gaseous matter caused it to begin coalescing and forming stars and galaxies."},
                {"q": "Does gravity only affect things with mass?", "a": "No, it affects all things with mass or energy."},
                {"q": "Why did stars and galaxies form?", "a": "They formed because the gravitational attraction of the original gaseous matter present in the Universe caused it to begin coalescing."},
                {"q": "Do ocean tides depend on the Moon?", "a": "Yes, the Moon's gravity causes the tides of the oceans."}
            ]
        },
        {
            "text": "Artificial intelligence (AI) is the intelligence of machines or software, as opposed to the intelligence of human beings or animals. AI applications include advanced web search engines, recommendation systems, understanding human speech, self-driving cars, and competing at the highest level in strategic games. AI research was founded as an academic discipline in 1956.",
            "qa": [
                {"q": "What is artificial intelligence?", "a": "Artificial intelligence is the intelligence of machines or software."},
                {"q": "How does AI contrast with human intelligence?", "a": "It is the intelligence of machines or software, as opposed to the intelligence of human beings or animals."},
                {"q": "What are some applications of AI?", "a": "AI applications include advanced web search engines, recommendation systems, understanding human speech, self-driving cars, and competing at strategic games."},
                {"q": "Can AI understand human speech?", "a": "Yes, understanding human speech is an AI application."},
                {"q": "Are self-driving cars an application of AI?", "a": "Yes, self-driving cars are an AI application."},
                {"q": "When was AI research founded as an academic discipline?", "a": "AI research was founded as an academic discipline in 1956."}
            ]
        }
    ]

    processed_data = []
    skipped_docs = 0
    total_qa = 0
    docs_used = 0

    for doc in documents_data:
        text = doc.get("text", "").strip()
        if not text:
            logger.info("Skipping empty document.")
            skipped_docs += 1
            continue
            
        docs_used += 1
        for pair in doc.get("qa", []):
            processed_data.append({
                "doc": text,
                "q": pair["q"],
                "a": pair["a"]
            })
            total_qa += 1

    os.makedirs('data', exist_ok=True)
    
    # Save as JSONL
    with open('data/doc_qa_dataset.jsonl', 'w', encoding='utf-8') as f:
        for item in processed_data:
            f.write(json.dumps(item) + "\n")
            
    # Save as HF dataset
    hf_dataset = Dataset.from_list(processed_data)
    hf_dataset.save_to_disk('data/doc_qa_hf_dataset')

    log_msg = (
        f"--- QA Data Generation Summary ---\n"
        f"Documents used: {docs_used}\n"
        f"Skipped documents (empty): {skipped_docs}\n"
        f"Total Q&A pairs generated: {total_qa}\n"
    )
    logger.info(log_msg)
    
    with open('data/qa_generation_log.txt', 'w', encoding='utf-8') as f:
        f.write(log_msg)

if __name__ == '__main__':
    generate_qa_dataset()
