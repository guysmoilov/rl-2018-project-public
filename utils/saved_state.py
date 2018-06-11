import sys

class SavedState:
    def __init__(self, state_dict, timestep, stats, replay_buffer):
        self.replay_buffer = replay_buffer
        self.state_dict = state_dict
        self.stats = stats
        self.timestep = timestep

def try_to_find_saved_state():
    if len(sys.argv) >= 2:
        maybe_saved_state = sys.argv[1]
        print("Checking if saved state exists in ", maybe_saved_state)
        try:
            with open(maybe_saved_state, 'rb'):
                print("Saved state exists")
                return maybe_saved_state
        except:
            print("Saved state doesn't exist")
            return None