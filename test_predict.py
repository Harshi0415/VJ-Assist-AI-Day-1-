
from model.predict import predict_ticket_category

sample_tickets = [
    "I was charged twice for my monthly subscription",
    "The application crashes whenever I click the login button",
    "I cannot reset my account password",
    "The server is down and users cannot access the application",
    "Please add a dark mode feature to the dashboard"
]

for ticket in sample_tickets:
    print("\nTicket:", ticket)

    try:
        result = predict_ticket_category(ticket)
        print("Prediction:", result)

    except (ValueError, RuntimeError) as error:
        print("Error:", error)
