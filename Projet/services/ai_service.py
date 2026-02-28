# services/ai_service.py
import os
import unicodedata
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, GenerationConfig

# 🔹 Configurer le cache local et le mode offline
os.environ["HF_HOME"] = "C:/Models/hf_cache"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 🔹 Chemin vers le modèle local
model_path = r"C:\Models\TinyLlama-1.1B-Chat"

# 🔹 Charger le tokenizer et le modèle en local
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)

# 🔹 Créer le pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=50,
    do_sample=False,
    temperature=0.3,
    device="cpu",               # change à 0 si GPU disponible sur Python 3.11/3.10
    pad_token_id=tokenizer.eos_token_id
)

# 🔹 Charger le contexte
with open("data/concession_context.txt", encoding="utf-8") as f:
    BUSINESS_CONTEXT = f.read()


# 🔹 Fonctions utilitaires
def remove_accents(text: str) -> str:
    """
    Transforme les lettres accentuées en lettres simples (é -> e, à -> a, etc.)
    """
    return ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')


def retrieve_from_context(question: str, context: str) -> str:
    """
    Recherche intelligente dans le contexte structuré.
    Retourne uniquement les informations pertinentes.
    """
    question_lower = question.lower()
    voitures_section, horaires_section, services_section = [], [], []

    lines = context.splitlines()
    section = None

    for line in lines:
        line_strip = line.strip()
        if line_strip.lower().startswith("horaires"):
            section = "horaires"
            continue
        elif line_strip.lower().startswith("services"):
            section = "services"
            continue
        elif line_strip.startswith("-") or "voiture" in line_strip.lower():
            if section is None:
                section = "voitures"

        if section == "voitures" and line_strip.startswith("-"):
            voitures_section.append(line_strip)
        elif section == "horaires" and line_strip.startswith("-"):
            horaires_section.append(line_strip)
        elif section == "services" and line_strip.startswith("-"):
            services_section.append(line_strip)

    # 🔹 Retourner la section pertinente
    q_norm = remove_accents(question_lower)
    if "electrique" in q_norm or "voiture" in q_norm or "modèle" in q_norm:
        return "\n".join(voitures_section)
    elif "horaire" in q_norm or "ouvert" in q_norm:
        return "\n".join(horaires_section)
    elif "service" in q_norm or "entretien" in q_norm or "sav" in q_norm:
        return "\n".join(services_section)

    return None


def filter_electric_models(relevant_text: str, question: str) -> str:
    """
    Si la question contient 'électrique', on ne garde que les modèles électriques
    (gestion des accents automatiquement).
    """
    q_norm = remove_accents(question.lower())
    if "electrique" in q_norm:
        filtered = [line for line in relevant_text.splitlines()
                    if "electrique" in remove_accents(line.lower())]
        return "\n".join(filtered) if filtered else relevant_text
    return relevant_text


def ask_local_ai(question: str) -> str:
    """
    Pose une question à TinyLlama et renvoie une réponse concise.
    """
    relevant_text = retrieve_from_context(question, BUSINESS_CONTEXT)
    if not relevant_text:
        return "Je ne dispose pas de cette information"

    relevant_text = filter_electric_models(relevant_text, question)

    # 🔹 Prompt minimal
    prompt = f"{relevant_text}\nQuestion : {question}\nRéponse :"

    gen_config = GenerationConfig(
        max_new_tokens=50,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    result = pipe(prompt, generation_config=gen_config)
    response_text = result[0]["generated_text"].strip()

    # 🔹 Nettoyer la sortie pour ne pas répéter le prompt
    response_lines = response_text.splitlines()
    for i, line in enumerate(response_lines):
        if line.strip().lower().startswith("question"):
            response_lines = response_lines[:i]
            break

    return "\n".join(response_lines).strip() or "Je ne dispose pas de cette information"