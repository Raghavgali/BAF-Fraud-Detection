#!/bin/sh
# Creates the extra databases the stack needs beyond the default POSTGRES_DB.
# (postgres:15-alpine has no bash, so use sh.)
# Runs ONCE, only on first initialization of the postgres data volume
# (docker-entrypoint-initdb.d scripts do not re-run if the volume already exists).
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    SELECT 'CREATE DATABASE airflow'
    WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'airflow')\gexec
EOSQL

echo "init-databases.sh: ensured 'airflow' database exists (mlflow uses POSTGRES_DB)"
