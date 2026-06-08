import mysql.connector

def connect_db():

    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="root",
        database="sarcasm_db"
    )

def save_prediction(
    text,
    prediction,
    confidence
):

    conn=connect_db()

    cursor=conn.cursor()

    query="""
    INSERT INTO predictions
    (input_text,prediction,confidence)
    VALUES(%s,%s,%s)
    """

    cursor.execute(
        query,
        (text,prediction,confidence)
    )

    conn.commit()

    conn.close()