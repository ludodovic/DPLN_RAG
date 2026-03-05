from utilities.dofusDB import dofusDB_API
from utilities.DPLN import DPLN_Scrapper



class Data_updater:
    def __init__(self):
        self.DDB_API = dofusDB_API()
        self.DPLN_Scrapper = DPLN_Scrapper()

    def update_data(self):
        # Placeholder for data updating logic
        print(f"Updating data from DDB_API and DPLN_Scrapper...")
        # Here you would add the actual code to fetch and update the data