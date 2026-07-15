from app.db.session import check_database_connection


def main() -> None:
    if check_database_connection():
        print("database ok")


if __name__ == "__main__":
    main()

