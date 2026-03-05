import requests

from config import setup_PATH_and_connect_to_local_mongodb_db

class DofusDB_API:
    def __init__(self, db_conn):
        self.base_url = "https://api.dofusdb.fr/"
        self.headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Referer": "TEST-Dofus_Avina"
        }
        self.db_conn = db_conn
    
    def get_route_from_api(self, route:str, limit:int=10, skip:int=0):
        url = f"{self.base_url}{route}"
        params = {
            "$limit": limit,
            "$skip": skip
        }
        response = requests.get(url, headers=self.headers, params=params)
        if response.status_code == 200:
            try:
                return {"stop": False, route: self.extract_relevant_info(response.json(), route), "error": None}
            except Exception as e:
                print(f"Error processing {route} data: {e}")
                return {"stop": True, route: [], "error": f"Error processing {route} data: {e}"}
        else:
            return {"stop": True, route: [], "error": f"API request failed with status code {response.status_code}"}

    def save_items(self, items: list):
        self.db_conn["DofusDB_Items"].insert_many(items)
    def save_monsters(self, monsters: list):
        self.db_conn["DofusDB_Monsters"].insert_many(monsters)

    def get_items(self, limit=10, skip=0):
        return self.get_route_from_api("items", limit, skip)
    def get_monsters(self, limit=10, skip=0):
        return self.get_route_from_api("monsters", limit, skip)
    
    def extract_relevant_info(self, data: dict, route: str) -> dict:
        if route == "items":
            return [{
                "_id": item.get("_id"),
                "name": item.get("name").get("fr"),
                "description": item.get("description").get("fr"),
                "img_link": item.get("img"),
                "type": item.get("type").get("name").get("fr"),
                "effects": item.get("effects")
            } for item in data.get("data")]
        elif route == "monsters":
            stats_to_keep = ["level", "lifePoints", "earthResistance", "airResistance", "fireResistance", "waterResistance", "neutralResistance", "paDodge", "pmDodge"]
            try:
                stats_min = {stat: data.get("data")[0].get("grades")[0].get(stat) for stat in stats_to_keep}
            except:
                stats_min = {}
            try:
                stats_max = {stat: data.get("data")[0].get("grades")[-1].get(stat) for stat in stats_to_keep}
            except:
                stats_max = {}
            for stat in stats_min.keys():
                if stat not in stats_to_keep:
                    stats_min.pop(stat, None)
                    stats_max.pop(stat, None)
            for stat in stats_max.keys():
                if stat not in stats_to_keep:
                    stats_min.pop(stat, None)
                    stats_max.pop(stat, None)
            return [{
                "_id": monster.get("_id"),
                "name": monster.get("name").get("fr"),
                "subareas": monster.get("subareas"),
                "stats_min": stats_min,
                "stats_max": stats_max,
                "spells": monster.get("spells"),
                "img_link": monster.get("img")
            } for monster in data.get("data")]
    
    def update_items(self, max_limit=50):
        print("Starting to fetch items from DofusDB API...")
        print("===========================================")
        stop = False
        skip = 0
        
        while not stop:
            print(f"|=={skip}/?")
            result = self.get_items(limit=max_limit, skip=skip)
            stop = result["stop"]
            items = result["items"]
            
            if items:
                self.save_items(items)
                skip += max_limit
                print(f"Fetched {len(items)} items, skipping to {skip} for next batch.")
            else:
                stop = True
                print("No more items to fetch.")    
    def update_monsters(self, max_limit=50):
        print("Starting to fetch monsters from DofusDB API...")
        print("===========================================")
        stop = False
        skip = 0
        
        while not stop:
            print(f"|=={skip}/?")
            result = self.get_monsters(limit=max_limit, skip=skip)
            stop = result["stop"]
            monsters = result["monsters"]
            
            if monsters:
                if len(monsters) == 0:
                    print("No monsters fetched, stopping.")
                    stop = True
                    break
                self.save_monsters(monsters)
                skip += max_limit
                print(f"Fetched {len(monsters)} monsters, skipping to {skip} for next batch.")
            else:
                stop = True
                print("No more monsters to fetch.")
    
    def save_vocabulary_in_file(self, filename: str):
        with open(filename, "w", encoding="utf-8") as f:
            items = self.db_conn["DofusDB_Items"].find({}, {"_id": 0, "name": 1})
            monsters = self.db_conn["DofusDB_Monsters"].find({}, {"_id": 0, "name": 1})
            for item in items:
                f.write(f"{item['name'].lower()}\n")
            for monster in monsters:
                f.write(f"{monster['name'].lower()}\n")

mongo_connection = setup_PATH_and_connect_to_local_mongodb_db("F:/Work/Coding/DPLN_RAG/src/config/config.json")
db_api = DofusDB_API(mongo_connection)
db_api.save_vocabulary_in_file("../../data/dofusdb_vocabulary.txt")