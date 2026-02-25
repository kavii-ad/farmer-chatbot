import sys
import pickle

# Ensure console uses UTF-8 encoding (fixes UnicodeEncodeError on Windows terminals)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Load trained model
try:
    with open("intent_model.pkl", "rb") as f:
        model, vectorizer = pickle.load(f)
except FileNotFoundError:
    print("Error: 'intent_model.pkl' not found. Run 'train_intent_model.py' first to create the model.")
    raise
except Exception as e:
    print("Error loading model:", e)
    raise

# Simple responses (for now)
responses = {
    "crop_recommendation": "🌱 Crop Recommendation: Based on your soil and season, crops like rice, wheat, maize, pulses, or vegetables may be suitable.",
    
    "disease_detection": "🦠 Disease Advice: Leaf yellowing, spots, or pests may indicate disease or pest attack. Use recommended pesticides or consult an expert.",
    
    "fertilizer_advice": "🧪 Fertilizer Advice: Use balanced fertilizers like NPK. Urea should be applied carefully as per crop stage and soil test.",
    
    "weather_advice": "🌦️ Weather Advice: Check rainfall and temperature before sowing or harvesting. Avoid farming during extreme weather.",
    
    "market_price": "💰 Market Advice: Crop prices vary daily. Check local market or government portals for today’s price.",
    
    "govt_scheme": "🏛️ Government Scheme: Farmers can benefit from schemes like PM-KISAN, crop insurance, and subsidy programs.",
    
    "general_query": "🌾 Farming Tip: Use good quality seeds, proper irrigation, and timely fertilizer application for better yield.",
    
    "unknown": "Sorry, I could not understand your question. Please ask a farming-related question."
}
print("🤖 Farmer Chatbot is ready!")
print("Type 'exit' to stop.\n")

try:
    while True:
        user_input = input("Farmer: ")

        if user_input.lower() == "exit":
            print("👋 Chatbot: Thank you! Happy farming.")
            break

        user_vector = vectorizer.transform([user_input])
        predicted_intent = model.predict(user_vector)[0]

        response = responses.get(predicted_intent, responses["unknown"])
        print("🤖 Chatbot:", response)
except KeyboardInterrupt:
    print("\n👋 Chatbot: Exiting. Goodbye!")
except Exception:
    import traceback
    print("An error occurred during the chat:")
    traceback.print_exc()
# Only print debug if a prediction was made
try:
    print("DEBUG: Predicted intent =", predicted_intent)
except NameError:
    pass
