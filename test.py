
import asyncio

from backend import (
    close_database_pool,
    initialize_database_pool,
    run_travel_agent,
)
# res = tavily_search("Best hotels in india")
# print(res)
async def main():
    await initialize_database_pool()
    try:
        user_input = input("Enter travel request: ")
        response = await run_travel_agent(
            user_input=user_input,
            thread_id="test_user",
        )
    finally:
        await close_database_pool()

    print("\nFINAL RESPONSE:\n")
    print(response["answer"])


if __name__ == "__main__":
    asyncio.run(main())