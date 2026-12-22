# Run and package NeuroEYE (Step 15)

## Run locally
Needs Python 3.10+ and Node.js 18.17+.

    bash start.sh

## Run with Docker
Needs Docker Desktop.

    docker compose up --build     # then open http://localhost:3000
    docker compose down           # stop

`backend/requirements.lock.txt` pins the Python versions used in the image.
`frontend/package-lock.json` pins the JavaScript versions.
After changing `requirements.txt`, regenerate the lock file.

## Data
Project data is stored in the browser. Use the same browser and address each time,
and export your results (Step 13) as a backup.
