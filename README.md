# Day 1: Day 1 - Build the Foundation for Smart Support Ticket Classifier API

SOLUTION :
VJ Assist AI is a smart support ticket classifier API developed using python and FastAPI.It is designed to help supoort team manage customer support requests efficiently.
For Day-1 ,I developed the backend foundation of the application.The project uses a CSV dataset containing 25 realistic customer support tickets related to web applications,CRMsystems,
mobile applications and cloud platforms.
The aplications loads the tickets dataset using pandas and provides REST API endpoints to retieve ticket information.

Technologies Used : Python3,Fast API,Uvicorn,Pandas,Pydantic,CSV
Project Structure : VJ-Assist-AI/
                    |
                    |--app/main.py
                    |
                    |--data/tickets.CSV
                    |
                    |--requirements.tx
                    |
                    |--README.md

Features Implemented:
Created a FastAPI application named VJ Assist AI API.
Prepared a CSV dataset containing 25 realistic customer support tickets.
Loaded the dataset using Pandas.
Created a Pydantic model to validate ticket response fields.
Implemented a health check endpoint to verify API status and total loaded tickets.
Implemented an endpoint to retrieve all support tickets.
Implemented an endpoint to retrieve an individual ticket using its ticket ID.
Added HTTP 404 error handling when a ticket is not found.

Test Case1 :Health check
Endpoint :/health
Result : API returns a running status and confirms that 25 tickets are loaded.
status:passed

Test Case2:Retrieve All tickets
Endpoint:/tickets
Result : returns all 25 support tickets records in JSON format
status:passed

Test Case3:Retrieve a Single Ticket
Endpoint:/tickets/TKT001
Result : returns the corresponding ticket details.
status:passed

Test Case 4: Invalid Ticket ID
Endpoint: /tickets/TKT999
Result: Returns HTTP 404 with the message "Ticket not found".
status: passed.


All four test cases were executed successfully. The API returned the expected JSON responses and handled invalid ticket IDs correctly.

The Day 1 backend foundation is completed successfully and is ready for further development.
