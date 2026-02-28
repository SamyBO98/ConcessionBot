# chat-cli.py
from services.ai_service import ask_local_ai

def main():
    print("🚗 Assistant IA Concessionnaire")

    while True:
        user_input = input("Client > ")
        if user_input.lower() in ["exit", "quit"]:
            print("Assistant > À bientôt 👋")
            break
        reply = ask_local_ai(user_input)
        print(f"Assistant > {reply}\n")

if __name__ == "__main__":
    main()