# Event model

## Event types
- shot_start
- ball_pocketed
- foul
- turn_end
- rack_end

## Common fields
- type
- ts (unix ms)
- frame_id
- table_id

## ball_pocketed fields
- ball_id
- pocket_id
- player_id (optional)

## foul fields
- code
- player_id
