"""Validated forms (Flask-WTF). Every form carries a CSRF token."""
from flask_wtf import FlaskForm
from wtforms import PasswordField, StringField, SubmitField
from wtforms.validators import DataRequired, Email, EqualTo, Length, ValidationError

from models import User


def _clean_email(value):
    return value.strip().lower() if isinstance(value, str) else value


class RegistrationForm(FlaskForm):
    email = StringField("Email", filters=[_clean_email],
                        validators=[DataRequired(message="Please enter your email."),
                                    Email(message="Enter a valid email address."),
                                    Length(max=120)])
    password = PasswordField("Password",
                             validators=[DataRequired(message="Please choose a password."),
                                         Length(min=8, max=128,
                                                message="Password must be 8 to 128 characters.")])
    confirm = PasswordField("Confirm password",
                            validators=[DataRequired(message="Please confirm your password."),
                                        EqualTo("password", message="Passwords do not match.")])
    submit = SubmitField("Create account")

    def validate_email(self, field):
        if User.query.filter_by(email=field.data).first():
            raise ValidationError("An account with this email already exists.")

    def validate_password(self, field):
        pw = field.data or ""
        if not (any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw)):
            raise ValidationError("Password must contain at least one letter and one number.")


class LoginForm(FlaskForm):
    email = StringField("Email", filters=[_clean_email],
                        validators=[DataRequired(message="Please enter your email.")])
    password = PasswordField("Password", validators=[DataRequired(message="Please enter your password.")])
    submit = SubmitField("Sign in")


class ActionForm(FlaskForm):
    """Empty form: only supplies the CSRF token for POST buttons (logout, run analysis)."""
